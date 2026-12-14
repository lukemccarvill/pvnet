"""Download June 2020 UKV cycles once and crop one shared store for the frozen top 10 GSPs.

The job is restartable at cycle boundaries. Each retained cycle crop contains
all 17 source variables in a shared grid box, with data populated only in the
selected GSPs' 24x24 patches. Raw GRIBs are deleted only after a cycle crop is
saved successfully.
"""

from __future__ import annotations

import os
import shutil
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import cfgrib
import numpy as np
import pandas as pd
import requests
import xarray as xr
import yaml
from dask.callbacks import Callback
from eccodes import codes_get, codes_grib_new_from_file, codes_release


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_CONFIG_PATH = REPO_ROOT / "Luke-ARC/configs/sampler_2020_8h_scaleup.yaml"
MODEL_CONFIG_PATH = REPO_ROOT / "Luke-ARC/configs/late_fusion_8h_scaleup.yaml"
WEEK_START = pd.Timestamp("2020-06-01T00:00:00Z")
WEEK_END = pd.Timestamp("2020-07-01T00:00:00Z")  # exclusive
SAMPLE_INTERVAL = pd.Timedelta(minutes=30)
CYCLE_HOURS = 3
WHOLESALES = (1, 2)
CHANNEL_SOURCE = {
    "t": "t", "dswrf": "sdswrf", "dlwrf": "sdlwrf", "hcc": "hcc",
    "mcc": "mcc", "lcc": "lcc", "sde": "sde", "r": "r", "vis": "vis",
    "si10": "si10", "wdir10": "wdir10", "prate": "prate", "hcct": "hcct",
    "cdcb": "cbh", "dpt": "dpt", "prmsl": "prmsl", "h": "h",
}


class DaskTaskProgress(Callback):
    """Periodically report Dask task completion during the final Zarr write."""

    def __init__(self, log_interval_seconds: float = 30.0) -> None:
        super().__init__()
        self.log_interval_seconds = log_interval_seconds

    def _start(self, dsk) -> None:
        self.total_tasks = len(dsk)
        self.finished_tasks = 0
        self.started_at = time.monotonic()
        self.last_report_at = self.started_at
        print(f"Zarr assembly Dask graph: {self.total_tasks:,} tasks", flush=True)

    def _posttask(self, key, result, dsk, state, task_id) -> None:
        self.finished_tasks += 1
        now = time.monotonic()
        if now - self.last_report_at < self.log_interval_seconds and self.finished_tasks < self.total_tasks:
            return
        percent = 100 * self.finished_tasks / max(self.total_tasks, 1)
        elapsed = now - self.started_at
        rate = self.finished_tasks / max(elapsed, 1e-9)
        print(
            f"Zarr assembly progress: {self.finished_tasks:,}/{self.total_tasks:,} tasks "
            f"({percent:.1f}%); elapsed {elapsed / 60:.1f} min; {rate:.1f} tasks/s",
            flush=True,
        )
        self.last_report_at = now


def retry_delay(headers: dict[str, str], attempt: int) -> float:
    retry_after = headers.get("Retry-After")
    if retry_after:
        try:
            return max(1.0, float(retry_after))
        except ValueError:
            try:
                retry_time = parsedate_to_datetime(retry_after)
                if retry_time.tzinfo is None:
                    retry_time = retry_time.replace(tzinfo=timezone.utc)
                return max(1.0, (retry_time - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    return min(300.0, 15.0 * (2 ** (attempt - 1)))


def download_file(url: str, destination: Path, token: str, max_attempts: int = 10) -> tuple[int, str]:
    """Stream a GRIB to disk, resuming partial bytes and backing off on 429/5xx."""
    partial = destination.with_suffix(destination.suffix + ".part")
    if destination.is_file() and destination.stat().st_size:
        return destination.stat().st_size, "already present"

    for attempt in range(1, max_attempts + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Authorization": f"Bearer {token}"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            should_retry = False
            print(
                f"  Download attempt {attempt}/{max_attempts}: {destination.name}; "
                f"resume offset {offset / 1e6:.1f} MB",
                flush=True,
            )
            with requests.get(url, headers=headers, stream=True, timeout=(30, 180)) as response:
                if response.status_code == 429 or 500 <= response.status_code < 600:
                    if attempt == max_attempts:
                        response.raise_for_status()
                    delay = retry_delay(response.headers, attempt)
                    print(
                        f"CEDA HTTP {response.status_code} for {destination.name}; "
                        f"Retry-After={response.headers.get('Retry-After')!r}; "
                        f"retry {attempt}/{max_attempts} in {delay:.0f}s.",
                        flush=True,
                    )
                    should_retry = True
                else:
                    response.raise_for_status()
                    if "text/html" in response.headers.get("Content-Type", "").lower():
                        raise RuntimeError(f"CEDA returned HTML instead of GRIB for {destination.name}")
                    append = offset > 0 and response.status_code == 206
                    if offset and not append:
                        offset = 0
                    content_range = response.headers.get("Content-Range", "")
                    expected_total = (
                        int(content_range.rsplit("/", 1)[1]) if "/" in content_range
                        else int(response.headers["Content-Length"]) + offset
                        if response.headers.get("Content-Length") else None
                    )
                    started_at = time.monotonic()
                    last_report_at = started_at
                    last_report_size = offset
                    bytes_written = offset
                    progress_interval_bytes = 50 * 1024 * 1024
                    with partial.open("ab" if append else "wb") as output:
                        for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                            if chunk:
                                output.write(chunk)
                                bytes_written += len(chunk)
                                now = time.monotonic()
                                if (
                                    bytes_written - last_report_size >= progress_interval_bytes
                                    or now - last_report_at >= 15
                                ):
                                    elapsed = max(now - started_at, 1e-6)
                                    rate_mbps = (bytes_written - offset) / 1e6 / elapsed
                                    total_text = (
                                        f"/{expected_total / 1e6:.1f} MB"
                                        if expected_total is not None else ""
                                    )
                                    print(
                                        f"  Download progress {destination.name}: "
                                        f"{bytes_written / 1e6:.1f}{total_text} MB "
                                        f"({rate_mbps:.1f} MB/s)",
                                        flush=True,
                                    )
                                    last_report_at = now
                                    last_report_size = bytes_written
                    actual_size = partial.stat().st_size
                    if expected_total is not None and actual_size != expected_total:
                        raise IOError(
                            f"Incomplete {destination.name}: got {actual_size:,} of "
                            f"{expected_total:,} bytes; partial retained for resume."
                        )
                    partial.replace(destination)
                    return actual_size, "downloaded"
            if should_retry:
                time.sleep(delay)
                continue
        except requests.RequestException as error:
            status = error.response.status_code if isinstance(error, requests.HTTPError) and error.response else None
            if status is not None and status != 429 and not 500 <= status < 600:
                raise
            if attempt == max_attempts:
                raise
            delay = min(300.0, 15.0 * (2 ** (attempt - 1)))
            print(f"Request failed for {destination.name}: {error}; retry in {delay:.0f}s.", flush=True)
            time.sleep(delay)
    raise RuntimeError(f"Failed to download {destination.name} after {max_attempts} attempts.")


def read_grid_metadata(grib_path: Path) -> dict[str, int | float]:
    with grib_path.open("rb") as stream:
        while True:
            gid = codes_grib_new_from_file(stream)
            if gid is None:
                break
            try:
                if codes_get(gid, "shortName") == "t" and codes_get(gid, "level") == 1:
                    return {
                        "nx": int(codes_get(gid, "Ni")), "ny": int(codes_get(gid, "Nj")),
                        "x_first": float(codes_get(gid, "X1InGridLengths")),
                        "x_last": float(codes_get(gid, "X2InGridLengths")),
                        "y_first": float(codes_get(gid, "Y1InGridLengths")),
                        "y_last": float(codes_get(gid, "Y2InGridLengths")),
                    }
            finally:
                codes_release(gid)
    raise ValueError(f"Could not read UKV grid metadata from {grib_path}")


def load_configuration():
    with DATA_CONFIG_PATH.open() as stream:
        data_cfg = yaml.safe_load(stream)["input_data"]
    with MODEL_CONFIG_PATH.open() as stream:
        model_cfg = yaml.safe_load(stream)["model"]
    ukv_cfg = data_cfg["nwp"]["ukv"]
    if not set(ukv_cfg["channels"]).issubset(CHANNEL_SOURCE):
        raise ValueError("Model-selected UKV channels are missing from the 17-channel source mapping.")
    return data_cfg, model_cfg, ukv_cfg


def main() -> None:
    data_root_text = os.environ.get("PVNET_DATA_ROOT", "").strip()
    if not data_root_text:
        raise RuntimeError("Set PVNET_DATA_ROOT to the persistent ARC data directory before submission.")
    token = os.environ.get("CEDA_TOKEN", "").strip()
    if not token:
        raise RuntimeError("CEDA_TOKEN was not passed to this batch job. See Luke-ARC/README.md.")

    data_root = Path(data_root_text).expanduser()
    diagnostic_dir = data_root / "public_bucket_diagnostic"
    pilot_dir = diagnostic_dir / "ukv_20200621_06"
    scaleup_dir = data_root / "scaleup_2020_june"
    raw_dir = scaleup_dir / "ukv_top10_june_2020_raw"
    crop_dir = scaleup_dir / "ukv_top10_june_2020_h120_f480_cycles"
    zarr_path = scaleup_dir / "ukv_top10_june_2020_h120_f480_sampler.zarr"
    for path in (raw_dir, crop_dir):
        path.mkdir(parents=True, exist_ok=True)
    if zarr_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing sampler store: {zarr_path}")

    data_cfg, model_cfg, ukv_cfg = load_configuration()
    sample_t0s = pd.date_range(WEEK_START, WEEK_END - SAMPLE_INTERVAL, freq=SAMPLE_INTERVAL)
    if len(sample_t0s) != 1440:
        raise ValueError(f"Expected 1,440 half-hour sample times; found {len(sample_t0s)}")
    nwp_step_minutes = int(ukv_cfg["time_resolution_minutes"])
    history_minutes = int(model_cfg["nwp_history_minutes"]["ukv"])
    forecast_minutes = int(model_cfg["nwp_forecast_minutes"]["ukv"])
    ukv_cfg["interval_start_minutes"] = -history_minutes
    ukv_cfg["interval_end_minutes"] = forecast_minutes
    nwp_length = (
        history_minutes + forecast_minutes
    ) // nwp_step_minutes + 1
    expected_interval_length = (
        ukv_cfg["interval_end_minutes"] - ukv_cfg["interval_start_minutes"]
    ) // nwp_step_minutes + 1
    if expected_interval_length != nwp_length:
        raise ValueError(
            f"UKV input window contains {expected_interval_length} times from config, "
            f"but the model expects {nwp_length} ({history_minutes} min history + "
            f"{forecast_minutes} min forecast at {nwp_step_minutes}-minute resolution)."
        )
    dropout_minutes = min(map(int, ukv_cfg["dropout_timedeltas_minutes"]))
    available_at_t0 = sample_t0s + pd.Timedelta(minutes=dropout_minutes)
    required_inits = pd.DatetimeIndex(
        available_at_t0.floor(f"{CYCLE_HOURS}h").unique()
    ).sort_values()

    pilot_grib = pilot_dir / "202006210600_u1096_ng_umqv_Wholesale1.grib"
    if not pilot_grib.is_file():
        raise FileNotFoundError(f"Missing verified pilot GRIB: {pilot_grib}")
    grid_info = read_grid_metadata(pilot_grib)
    manifest_path = scaleup_dir / "top10_gsp_latest_capacity.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Run the PV_Live selection step first: {manifest_path}")
    manifest = __import__("json").loads(manifest_path.read_text())
    selected_gsp_ids = [int(row["gsp_id"]) for row in manifest["selected_gsps"]]
    if len(selected_gsp_ids) != 10 or len(set(selected_gsp_ids)) != 10:
        raise ValueError(f"Expected 10 unique GSP IDs in {manifest_path}")
    locations_path = (
        Path(__import__("ocf_data_sampler").__file__).parent
        / "gsp_location_data_legacy_format" / "uk_gsp_locations_20250109.csv"
    )
    locations = pd.read_csv(locations_path, usecols=["gsp_id", "gsp_name", "x_osgb", "y_osgb"])
    selected_locations = locations.loc[locations.gsp_id.isin(selected_gsp_ids)].copy()
    if set(selected_locations.gsp_id.astype(int)) != set(selected_gsp_ids):
        raise LookupError("One or more selected GSP IDs are missing from OCF's UKV location table.")
    ukv_x = np.linspace(grid_info["x_first"], grid_info["x_last"], grid_info["nx"])
    ukv_y = np.linspace(grid_info["y_first"], grid_info["y_last"], grid_info["ny"])[::-1]
    centers = {}
    for row in selected_locations.itertuples(index=False):
        centers[int(row.gsp_id)] = (
            int(np.abs(ukv_x - float(row.x_osgb)).argmin()),
            int(np.abs(ukv_y - float(row.y_osgb)).argmin()),
        )
    x_start = min(center[0] - 12 for center in centers.values())
    x_stop = max(center[0] + 12 for center in centers.values())
    y_start = min(center[1] - 12 for center in centers.values())
    y_stop = max(center[1] + 12 for center in centers.values())
    x_slice = slice(x_start, x_stop)
    y_slice = slice(y_start, y_stop)
    if x_slice.start < 0 or y_slice.start < 0 or x_slice.stop > len(ukv_x) or y_slice.stop > len(ukv_y):
        raise ValueError("The combined top-10 GSP crops extend beyond the UKV grid.")
    if not np.allclose(np.diff(ukv_x), 2000) or not np.allclose(np.diff(ukv_y), 2000):
        raise ValueError("Expected 2 km UKV grid spacing.")

    print(f"Month: {WEEK_START} to {WEEK_END} UTC (end exclusive)", flush=True)
    print(f"Frozen top-10 GSPs: {selected_gsp_ids}", flush=True)
    print(f"Shared UKV grid box: {x_slice.stop - x_slice.start} x {y_slice.stop - y_slice.start} cells; each GSP retains a 24x24 patch", flush=True)
    print(
        f"UKV model input window: {ukv_cfg['interval_start_minutes']} to "
        f"+{ukv_cfg['interval_end_minutes']} minutes; {nwp_length} steps at "
        f"{nwp_step_minutes}-minute resolution",
        flush=True,
    )
    print(f"UKV cycles: {len(required_inits)}; GRIBs: {len(required_inits) * len(WHOLESALES)}", flush=True)
    print(f"Raw GRIB directory: {raw_dir}", flush=True)
    print(f"Per-cycle crop directory: {crop_dir}", flush=True)
    print(f"Final sampler store: {zarr_path}", flush=True)

    crop_paths = []
    for cycle_number, init_time in enumerate(required_inits, start=1):
        crop_path = crop_dir / f"ukv_top10_{init_time:%Y%m%dT%H%MZ}.nc"
        crop_paths.append(crop_path)
        if crop_path.is_file() and crop_path.stat().st_size > 0:
            print(f"[{cycle_number}/{len(required_inits)}] Reusing {crop_path.name}", flush=True)
            continue

        rows = []
        for wholesale in WHOLESALES:
            filename = f"{init_time:%Y%m%d%H%M}_u1096_ng_umqv_Wholesale{wholesale}.grib"
            url = (
                "https://dap.ceda.ac.uk/badc/ukmo-nwp/data/ukv-grib/"
                f"{init_time:%Y/%m/%d}/{filename}?download=1"
            )
            rows.append((filename, url))
        cycle_paths = []
        for filename, url in rows:
            pilot_or_manual = pilot_dir / filename
            raw_path = raw_dir / filename
            if pilot_or_manual.is_file() and pilot_or_manual.stat().st_size > 0:
                cycle_paths.append(pilot_or_manual)
                print(f"  Reusing existing GRIB {filename}", flush=True)
            else:
                size, state = download_file(url, raw_path, token)
                print(f"  {state}: {filename} ({size / 1e6:.1f} MB)", flush=True)
                time.sleep(3)
                cycle_paths.append(raw_path)

        # Determine the valid-time fields needed by samples assigned to this init.
        assigned = sample_t0s[available_at_t0.floor(f"{CYCLE_HOURS}h") == init_time]
        target_times = set()
        for t0 in assigned:
            start = (t0 + pd.Timedelta(minutes=ukv_cfg["interval_start_minutes"])).ceil(f"{nwp_step_minutes}min")
            end = (t0 + pd.Timedelta(minutes=ukv_cfg["interval_end_minutes"])).ceil(f"{nwp_step_minutes}min")
            times_for_t0 = pd.date_range(start, end, freq=f"{nwp_step_minutes}min")
            if len(times_for_t0) != nwp_length:
                raise ValueError(
                    f"Expected {nwp_length} UKV valid times for t0={t0}, got {len(times_for_t0)}: "
                    f"{times_for_t0[0]} to {times_for_t0[-1]}"
                )
            target_times.update(times_for_t0)
        target_times = pd.DatetimeIndex(sorted(target_times))
        steps = np.asarray([(valid_time - init_time).to_timedelta64() for valid_time in target_times])
        if np.any(steps < np.timedelta64(0, "h")) or np.any(steps > np.timedelta64(36, "h")):
            raise ValueError(f"Required UKV leads outside 0–36 h for {init_time}: {steps}")

        current_grid = read_grid_metadata(cycle_paths[0])
        if current_grid != grid_info:
            raise ValueError(f"UKV grid changed at {init_time}: {current_grid}")
        values_by_channel = {}
        for grib_path in cycle_paths:
            with xr.set_options(use_new_combine_kwarg_defaults=True):
                groups = cfgrib.open_datasets(str(grib_path), backend_kwargs={"indexpath": ""})
            try:
                for ds in groups:
                    for channel, source_var in CHANNEL_SOURCE.items():
                        if channel in values_by_channel or source_var not in ds.data_vars:
                            continue
                        field = ds[source_var]
                        if channel == "t":
                            field = field.sel(heightAboveGround=1)
                        field = field.sel(step=steps)
                        values = np.asarray(field.values, dtype=np.float32)
                        expected = (len(steps), grid_info["nx"] * grid_info["ny"])
                        if values.shape != expected:
                            raise ValueError(f"Unexpected {source_var} shape in {grib_path.name}: {values.shape}; expected {expected}")
                        values = values.reshape(len(steps), grid_info["ny"], grid_info["nx"])[:, ::-1, :]
                        mosaic = np.full(
                            (len(steps), y_slice.stop - y_slice.start, x_slice.stop - x_slice.start),
                            np.nan,
                            dtype=np.float32,
                        )
                        for center_i, center_j in centers.values():
                            source_y = slice(center_j - 12, center_j + 12)
                            source_x = slice(center_i - 12, center_i + 12)
                            target_y = slice(source_y.start - y_slice.start, source_y.stop - y_slice.start)
                            target_x = slice(source_x.start - x_slice.start, source_x.stop - x_slice.start)
                            mosaic[:, target_y, target_x] = values[:, source_y, source_x]
                        values_by_channel[channel] = mosaic
            finally:
                for ds in groups:
                    ds.close()
        missing_channels = [channel for channel in CHANNEL_SOURCE if channel not in values_by_channel]
        if missing_channels:
            raise ValueError(f"Missing UKV channels at {init_time}: {missing_channels}")

        cycle_values = np.stack([values_by_channel[c] for c in CHANNEL_SOURCE], axis=1)
        hcct_index = list(CHANNEL_SOURCE).index("hcct")
        cycle_values[:, hcct_index] = np.where(cycle_values[:, hcct_index] < 0, np.nan, cycle_values[:, hcct_index])
        cycle_values = np.transpose(cycle_values, (0, 1, 3, 2))
        cycle_ds = xr.Dataset(
            {"UKV": (("init_time", "step", "variable", "x", "y"), cycle_values[None, ...])},
            coords={
                "init_time": [init_time.tz_convert(None).to_datetime64()], "step": steps,
                "variable": list(CHANNEL_SOURCE), "x": ukv_x[x_slice], "y": ukv_y[y_slice],
            },
        )
        temporary_crop = crop_path.with_suffix(".nc.part")
        cycle_ds.to_netcdf(
            temporary_crop, engine="h5netcdf",
            encoding={"UKV": {"zlib": True, "complevel": 2, "_FillValue": -9999.0}},
        )
        temporary_crop.replace(crop_path)
        step_count = cycle_ds.sizes["step"]
        cycle_ds.close()
        for path in cycle_paths:
            if path.parent == raw_dir:
                path.unlink(missing_ok=True)
        print(f"[{cycle_number}/{len(required_inits)}] Saved {crop_path.name}; {step_count} valid times", flush=True)

    missing_crops = [path for path in crop_paths if not path.is_file() or not path.stat().st_size]
    if missing_crops:
        raise FileNotFoundError(f"Missing cycle crops: {missing_crops[:3]}")
    temp_zarr = zarr_path.with_name(zarr_path.name + ".building")
    if temp_zarr.exists():
        print(f"Removing incomplete temporary Zarr; all cycle crops are checkpointed: {temp_zarr}", flush=True)
        shutil.rmtree(temp_zarr)
    print("Assembling sampler Zarr from the 240 cycle checkpoints using Dask chunks.", flush=True)
    cycle_datasets = [
        xr.open_dataset(
            path,
            engine="h5netcdf",
            # Align Dask reads with the NetCDF/HDF5 chunks on disk. The final
            # Zarr write rechunks to the sampler layout below.
            chunks="auto",
        )
        for path in crop_paths
    ]
    try:
        # All cycle crops are retained on disk; open them lazily and write
        # bounded spatial/time chunks so assembly does not load the full month
        # of broad sparse crops into memory at once.
        week_ukv = xr.concat(
            cycle_datasets,
            dim="init_time",
            join="outer",
            data_vars="all",
            coords="minimal",
            compat="override",
        ).sortby("init_time")
        week_ukv = week_ukv.chunk(
            {"init_time": 1, "step": 1, "variable": len(CHANNEL_SOURCE), "x": 128, "y": 128}
        )
        with DaskTaskProgress():
            week_ukv.to_zarr(
                temp_zarr, mode="w", consolidated=True, zarr_format=2,
                encoding={
                    "UKV": {
                        "_FillValue": np.nan,
                        "chunks": (1, 1, len(CHANNEL_SOURCE), 128, 128),
                    },
                    "init_time": {"units": "hours since 1970-01-01 00:00:00", "dtype": "int64"},
                    "step": {"units": "hours", "dtype": "int64"},
                },
            )
    except Exception:
        if temp_zarr.exists():
            shutil.rmtree(temp_zarr)
        raise
    finally:
        for dataset in cycle_datasets:
            dataset.close()
    temp_zarr.rename(zarr_path)
    print(f"Completed UKV sampler store: {zarr_path}", flush=True)
    print(
        f"Cycles/crops: {len(crop_paths)}; stored variables: {len(CHANNEL_SOURCE)}; "
        f"model-selected variables: {len(ukv_cfg['channels'])}; "
        f"shared sparse grid: {len(ukv_x[x_slice])} x {len(ukv_y[y_slice])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
