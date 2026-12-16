"""Build a restartable all-GSP sparse UKV crop store for a configurable UTC period.

For each cycle, download each wholesale file once, retain all 17 source fields,
and populate only buffered patches around every GSP location in a common UKV
grid. Per-cycle crops and a location manifest make the resulting store reusable
for smaller model crops and later GSP selection.
"""

from __future__ import annotations

import json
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
DEFAULT_START = pd.Timestamp("2020-06-21T00:00:00Z")
DEFAULT_END = pd.Timestamp("2020-06-28T00:00:00Z")  # exclusive; one-week pilot
SAMPLE_INTERVAL = pd.Timedelta(minutes=30)
PATCH_SIZE = 32
PATCH_HALF = PATCH_SIZE // 2
CYCLE_HOURS = 3
WHOLESALES = (1, 2)
RETRY_INTERVAL_SECONDS = int(os.environ.get("UKV_RETRY_INTERVAL_SECONDS", "300"))
RETRY_INITIAL_SECONDS = int(os.environ.get("UKV_RETRY_INITIAL_SECONDS", "15"))
MAX_RETRY_ATTEMPTS = int(os.environ.get("UKV_MAX_RETRY_ATTEMPTS", "221"))
if RETRY_INTERVAL_SECONDS < 1 or RETRY_INITIAL_SECONDS < 1 or MAX_RETRY_ATTEMPTS < 1:
    raise ValueError("UKV retry intervals and maximum attempts must all be positive")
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


class MissingCEDAFileError(FileNotFoundError):
    """A requested CEDA object returned HTTP 404 and should not be retried."""


def retry_delay(headers: dict[str, str], attempt: int) -> float:
    backoff = min(
        float(RETRY_INTERVAL_SECONDS),
        float(RETRY_INITIAL_SECONDS) * (2 ** min(attempt - 1, 30)),
    )
    retry_after = headers.get("Retry-After")
    if retry_after:
        try:
            return max(backoff, float(retry_after))
        except ValueError:
            try:
                retry_time = parsedate_to_datetime(retry_after)
                if retry_time.tzinfo is None:
                    retry_time = retry_time.replace(tzinfo=timezone.utc)
                return max(
                    backoff,
                    (retry_time - datetime.now(timezone.utc)).total_seconds(),
                )
            except (TypeError, ValueError, OverflowError):
                pass
    return backoff


def download_file(
    url: str,
    destination: Path,
    token: str,
    max_attempts: int = MAX_RETRY_ATTEMPTS,
) -> tuple[int, str]:
    """Stream a GRIB to disk and retry transient errors for up to 18 hours by default."""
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
                if response.status_code == 404:
                    raise MissingCEDAFileError(
                        f"CEDA file is absent (HTTP 404): {url}"
                    )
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
            delay = retry_delay({}, attempt)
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
    default_retry_hours = sum(
        retry_delay({}, attempt) for attempt in range(1, MAX_RETRY_ATTEMPTS)
    ) / 3600
    print(
        f"CEDA transient-error retry policy: exponential backoff from {RETRY_INITIAL_SECONDS}s "
        f"to {RETRY_INTERVAL_SECONDS}s, "
        f"{MAX_RETRY_ATTEMPTS} attempts (~{default_retry_hours:.1f}h of waits); "
        "longer Retry-After headers are honored.",
        flush=True,
    )

    data_root = Path(data_root_text).expanduser()
    diagnostic_dir = data_root / "public_bucket_diagnostic"
    pilot_dir = diagnostic_dir / "ukv_20200621_06"
    scaleup_root = data_root / "scaleup_2020_2021_ukv_all_gsps"

    def utc_env_timestamp(name: str, default: pd.Timestamp) -> pd.Timestamp:
        value = os.environ.get(name, "").strip()
        timestamp = pd.Timestamp(value) if value else default
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        else:
            timestamp = timestamp.tz_convert("UTC")
        return timestamp

    period_start = utc_env_timestamp("UKV_START_UTC", DEFAULT_START)
    period_end = utc_env_timestamp("UKV_END_UTC", DEFAULT_END)
    if period_end <= period_start:
        raise ValueError(f"End must be after start: {period_start} to {period_end}")
    if period_start.minute not in (0, 30) or period_start.second or period_start.microsecond:
        raise ValueError("UKV_START_UTC must align to a half-hour boundary.")
    if period_end.minute not in (0, 30) or period_end.second or period_end.microsecond:
        raise ValueError("UKV_END_UTC must align to a half-hour boundary.")

    period_tag = f"{period_start:%Y%m%dT%H%MZ}_{period_end:%Y%m%dT%H%MZ}"
    period_dir = scaleup_root / period_tag
    raw_dir = scaleup_root / "raw"
    crop_dir = scaleup_root / "cycles_32px"
    zarr_path = period_dir / "ukv_all_gsps_32px_h120_f480_sampler.zarr"
    patch_manifest_path = scaleup_root / "gsp_patch_manifest_32px.csv"
    run_manifest_path = period_dir / "run_manifest.json"
    missing_cycles_path = period_dir / "missing_cycles.csv"
    period_dir.mkdir(parents=True, exist_ok=True)
    scaleup_root.mkdir(parents=True, exist_ok=True)
    for path in (raw_dir, crop_dir):
        path.mkdir(parents=True, exist_ok=True)
    if zarr_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing sampler store: {zarr_path}")

    data_cfg, model_cfg, ukv_cfg = load_configuration()
    sample_t0s = pd.date_range(period_start, period_end - SAMPLE_INTERVAL, freq=SAMPLE_INTERVAL)
    if sample_t0s.empty:
        raise ValueError("The requested period contains no half-hour sample origins.")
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
    locations_path = (
        Path(__import__("ocf_data_sampler").__file__).parent
        / "gsp_location_data_legacy_format" / "uk_gsp_locations_20250109.csv"
    )
    locations = pd.read_csv(locations_path, usecols=["gsp_id", "gsp_name", "x_osgb", "y_osgb"])
    for column in ["gsp_id", "x_osgb", "y_osgb"]:
        locations[column] = pd.to_numeric(locations[column], errors="coerce")
    locations = (locations.dropna(subset=["gsp_id", "x_osgb", "y_osgb"])
                 .loc[lambda frame: frame.gsp_id > 0]
                 .drop_duplicates("gsp_id", keep="last")
                 .sort_values("gsp_id").reset_index(drop=True))
    if locations.empty:
        raise ValueError(f"No valid GSP locations in {locations_path}")

    ukv_x = np.linspace(grid_info["x_first"], grid_info["x_last"], grid_info["nx"])
    ukv_y = np.linspace(grid_info["y_first"], grid_info["y_last"], grid_info["ny"])[::-1]
    centers = {}
    patch_rows = []
    x_start, x_stop = len(ukv_x), 0
    y_start, y_stop = len(ukv_y), 0
    for row in locations.itertuples(index=False):
        gsp_id = int(row.gsp_id)
        center_i = int(np.abs(ukv_x - float(row.x_osgb)).argmin())
        center_j = int(np.abs(ukv_y - float(row.y_osgb)).argmin())
        xa, xb = center_i - PATCH_HALF, center_i + PATCH_HALF
        ya, yb = center_j - PATCH_HALF, center_j + PATCH_HALF
        if xa < 0 or ya < 0 or xb > len(ukv_x) or yb > len(ukv_y):
            raise ValueError(
                f"GSP {gsp_id} ({row.gsp_name}) 32x32 patch [{xa}:{xb}, {ya}:{yb}] "
                f"extends beyond the UKV grid ({len(ukv_x)}x{len(ukv_y)})."
            )
        centers[gsp_id] = (center_i, center_j)
        x_start, x_stop = min(x_start, xa), max(x_stop, xb)
        y_start, y_stop = min(y_start, ya), max(y_stop, yb)
        patch_rows.append({
            "gsp_id": gsp_id, "gsp_name": str(row.gsp_name),
            "x_osgb": float(row.x_osgb), "y_osgb": float(row.y_osgb),
            "center_x_index": center_i, "center_y_index": center_j,
            "x_start_index": xa, "x_stop_index_exclusive": xb,
            "y_start_index": ya, "y_stop_index_exclusive": yb,
            "patch_size_pixels": PATCH_SIZE,
        })
    x_slice = slice(x_start, x_stop)
    y_slice = slice(y_start, y_stop)
    if not np.allclose(np.diff(ukv_x), 2000) or not np.allclose(np.diff(ukv_y), 2000):
        raise ValueError("Expected 2 km UKV grid spacing.")

    retained_mask = np.zeros((len(ukv_x[x_slice]), len(ukv_y[y_slice])), dtype=bool)
    for center_i, center_j in centers.values():
        retained_mask[
            center_i - PATCH_HALF - x_slice.start:center_i + PATCH_HALF - x_slice.start,
            center_j - PATCH_HALF - y_slice.start:center_j + PATCH_HALF - y_slice.start,
        ] = True
    patch_manifest = pd.DataFrame(patch_rows)
    if patch_manifest_path.exists():
        saved_manifest = pd.read_csv(patch_manifest_path)
        if not saved_manifest.equals(patch_manifest):
            try:
                # CSV float parsing can perturb projected coordinates by tiny
                # round-off amounts. Compare values with a sub-micrometre
                # tolerance while keeping integer indices and text exact.
                pd.testing.assert_frame_equal(
                    saved_manifest,
                    patch_manifest,
                    check_dtype=False,
                    check_exact=False,
                    rtol=0.0,
                    atol=1e-6,
                )
            except AssertionError as exc:
                raise ValueError(
                    f"The saved GSP/grid manifest differs from the current OCF location table or UKV grid: "
                    f"{patch_manifest_path}. Details: {exc}"
                ) from exc
            print(
                "Saved GSP/grid manifest matches current locations and grid "
                "within CSV float-rounding tolerance; reusing crop cache.",
                flush=True,
            )
    else:
        patch_manifest.to_csv(patch_manifest_path, index=False)

    print(f"UTC period: {period_start} to {period_end} (end exclusive)", flush=True)
    print(f"GSP locations: {len(locations)}; source: {locations_path.name}", flush=True)
    print(f"Buffered patch per GSP: {PATCH_SIZE}x{PATCH_SIZE} pixels at 2 km grid spacing", flush=True)
    print(
        f"Shared sparse grid box: {x_slice.stop - x_slice.start} x {y_slice.stop - y_slice.start}; "
        f"retained cells: {int(retained_mask.sum()):,} "
        f"({100 * retained_mask.mean():.1f}% of the shared box)", flush=True
    )
    print(
        f"UKV model input window: {ukv_cfg['interval_start_minutes']} to "
        f"+{ukv_cfg['interval_end_minutes']} minutes; {nwp_length} steps at "
        f"{nwp_step_minutes}-minute resolution; all {len(CHANNEL_SOURCE)} source fields retained",
        flush=True,
    )
    print(f"UKV cycles: {len(required_inits)}; GRIBs: {len(required_inits) * len(WHOLESALES)}", flush=True)
    print(f"Raw GRIB directory: {raw_dir}", flush=True)
    print(f"Per-cycle crop directory: {crop_dir}", flush=True)
    print(f"Patch manifest: {patch_manifest_path}", flush=True)
    print(f"Final sampler store: {zarr_path}", flush=True)

    crop_paths = []
    missing_cycles = []
    for cycle_number, init_time in enumerate(required_inits, start=1):
        crop_path = crop_dir / f"ukv_all_gsps_{init_time:%Y%m%dT%H%MZ}.nc"
        if crop_path.is_file() and crop_path.stat().st_size > 0:
            crop_paths.append(crop_path)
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
        try:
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
        except MissingCEDAFileError as exc:
            missing_cycles.append({
                "init_time_utc": init_time.isoformat(),
                "missing_files": filename,
                "reason": str(exc),
            })
            pd.DataFrame(
                missing_cycles,
                columns=["init_time_utc", "missing_files", "reason"],
            ).to_csv(missing_cycles_path, index=False)
            print(
                f"[{cycle_number}/{len(required_inits)}] Missing UKV cycle {init_time} UTC; "
                f"skipping this cycle; recorded in {missing_cycles_path}: {exc}",
                flush=True,
            )
            continue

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
                            source_y = slice(center_j - PATCH_HALF, center_j + PATCH_HALF)
                            source_x = slice(center_i - PATCH_HALF, center_i + PATCH_HALF)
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
        no_data_gsps = []
        for patch_row in patch_rows:
            xa = patch_row["x_start_index"] - x_slice.start
            xb = patch_row["x_stop_index_exclusive"] - x_slice.start
            ya = patch_row["y_start_index"] - y_slice.start
            yb = patch_row["y_stop_index_exclusive"] - y_slice.start
            patch_values = cycle_values[:, :, xa:xb, ya:yb]
            if not np.isfinite(patch_values).any():
                no_data_gsps.append(patch_row["gsp_id"])
        if no_data_gsps:
            raise ValueError(f"No finite UKV values found in this cycle for GSP patches: {no_data_gsps}")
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
        crop_paths.append(crop_path)
        step_count = cycle_ds.sizes["step"]
        cycle_ds.close()
        for path in cycle_paths:
            if path.parent == raw_dir:
                path.unlink(missing_ok=True)
        print(f"[{cycle_number}/{len(required_inits)}] Saved {crop_path.name}; {step_count} valid times", flush=True)

    missing_crops = [path for path in crop_paths if not path.is_file() or not path.stat().st_size]
    if missing_crops:
        raise FileNotFoundError(f"Missing cycle crops: {missing_crops[:3]}")
    if not crop_paths:
        raise RuntimeError("No UKV cycles were available to assemble into a sampler store.")
    pd.DataFrame(
        missing_cycles,
        columns=["init_time_utc", "missing_files", "reason"],
    ).to_csv(missing_cycles_path, index=False)
    if missing_cycles:
        print(
            f"UKV missing-cycle report: {len(missing_cycles)} of {len(required_inits)} "
            f"cycles unavailable; report: {missing_cycles_path}",
            flush=True,
        )
    temp_zarr = zarr_path.with_name(zarr_path.name + ".building")
    if temp_zarr.exists():
        print(f"Removing incomplete temporary Zarr; all cycle crops are checkpointed: {temp_zarr}", flush=True)
        shutil.rmtree(temp_zarr)
    print(f"Assembling sampler Zarr from {len(crop_paths)} per-cycle checkpoints using Dask chunks.", flush=True)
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
                    # Three-hour init times are exact integer hours; encode them
                    # in hours rather than fractional days.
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
    with xr.open_zarr(temp_zarr, consolidated=True) as check_store:
        expected_dims = {"init_time", "step", "variable", "x", "y"}
        if set(check_store["UKV"].dims) != expected_dims:
            raise ValueError(f"Unexpected dimensions in assembled UKV store: {check_store['UKV'].dims}")
        stored_variables = list(map(str, check_store["variable"].values))
        if stored_variables != list(CHANNEL_SOURCE):
            raise ValueError(f"Unexpected stored UKV variables: {stored_variables}")
        if check_store.sizes["init_time"] != len(crop_paths):
            raise ValueError(
                f"Assembled UKV store has {check_store.sizes['init_time']} cycles; "
                f"expected {len(crop_paths)} available cycles."
            )
    temp_zarr.rename(zarr_path)
    final_bytes = sum(path.stat().st_size for path in zarr_path.rglob("*") if path.is_file())
    run_manifest = {
        "period_start_utc": period_start.isoformat(),
        "period_end_utc_exclusive": period_end.isoformat(),
        "gsp_count": len(locations),
        "gsp_location_source": str(locations_path),
        "gsp_patch_manifest": str(patch_manifest_path),
        "patch_size_pixels": PATCH_SIZE,
        "grid_spacing_metres": 2000,
        "bounding_grid_shape_xy": [int(len(ukv_x[x_slice])), int(len(ukv_y[y_slice]))],
        "retained_unique_grid_cells": int(retained_mask.sum()),
        "retained_fraction_of_bounding_box": float(retained_mask.mean()),
        "requested_cycle_count": len(required_inits),
        "cycle_count": len(crop_paths),
        "missing_cycle_count": len(missing_cycles),
        "missing_cycles": missing_cycles,
        "missing_cycles_report": str(missing_cycles_path),
        "wholesale_files_per_cycle": list(WHOLESALES),
        "stored_variables": list(CHANNEL_SOURCE),
        "model_selected_variables": list(ukv_cfg["channels"]),
        "download_retry_interval_seconds": RETRY_INTERVAL_SECONDS,
        "download_max_attempts": MAX_RETRY_ATTEMPTS,
        "history_minutes": history_minutes,
        "forecast_minutes": forecast_minutes,
        "sampler_store": str(zarr_path),
        "sampler_store_bytes": int(final_bytes),
    }
    run_manifest_path.write_text(json.dumps(run_manifest, indent=2) + "\n")
    print(f"Completed UKV all-GSP pilot store: {zarr_path}", flush=True)
    print(
        f"Cycles/crops: {len(crop_paths)} available / {len(required_inits)} requested "
        f"({len(missing_cycles)} missing); GSP patches: {len(locations)} x "
        f"{PATCH_SIZE}x{PATCH_SIZE}; stored variables: {len(CHANNEL_SOURCE)}; "
        f"model-selected variables: {len(ukv_cfg['channels'])}; "
        f"shared sparse grid: {len(ukv_x[x_slice])} x {len(ukv_y[y_slice])}",
        flush=True,
    )
    print(f"Final sampler store size: {final_bytes / 1e9:.2f} GB", flush=True)
    print(f"Run manifest: {run_manifest_path}", flush=True)


if __name__ == "__main__":
    main()
