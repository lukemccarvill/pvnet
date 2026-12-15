"""Stage one month of public 5-minute RSS scans for the frozen top-10 GSP cohort.

This stages only the 11 configured non-HRV channels and sparse 24x24 GSP
patches. Each frame batch is a restartable checkpoint. Missing source scans are
preserved as gaps in the time coordinate. Example: ``--month 2020-07``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import ocf_blosc2  # noqa: F401; register the public archive codec
import pandas as pd
import xarray as xr
import yaml
from numcodecs import Blosc
from ocf_data_sampler.load.satellite import open_sat_data
from ocf_data_sampler.select import Location
from ocf_data_sampler.torch_datasets.utils import (
    add_alterate_coordinate_projections,
    slice_datasets_by_space,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_CONFIG_PATH = REPO_ROOT / "Luke-ARC/configs/sampler_2020_8h_scaleup.yaml"
PUBLIC_SATELLITE_TEMPLATE = (
    "gs://public-datasets-eumetsat-solar-forecasting/satellite/"
    "EUMETSAT/SEVIRI_RSS/v4/{year}_nonhrv.zarr"
)
MANIFEST_RELATIVE = Path("scaleup_2020_june/top10_gsp_latest_capacity.json")
IMAGE_SIZE = 24
CHANNEL_COUNT = 11
BATCH_SIZE = 30
SCAN = pd.Timedelta(minutes=5)
CONTEXT_MINUTES = 30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", required=True, help="Calendar month as YYYY-MM")
    parser.add_argument("--data-root", type=Path, help="Defaults to PVNET_DATA_ROOT")
    return parser.parse_args()


def validate_part(
    path: Path,
    expected_times: pd.DatetimeIndex,
    expected_x: np.ndarray,
    expected_y: np.ndarray,
    expected_gsp_ids: list[int],
) -> bool:
    with xr.open_zarr(path, consolidated=True) as part:
        times = pd.DatetimeIndex(pd.to_datetime(part.time.values))
        da = part["satellite_actual"]
        return (
            times.equals(expected_times)
            and da.shape == (len(expected_times), CHANNEL_COUNT, len(expected_x), len(expected_y))
            and tuple(da.dims) == ("time", "variable", "x_geostationary", "y_geostationary")
            and list(part.attrs.get("selected_gsp_ids", [])) == expected_gsp_ids
            and np.allclose(part.x_geostationary.values, expected_x, rtol=0, atol=1e-3)
            and np.allclose(part.y_geostationary.values, expected_y, rtol=0, atol=1e-3)
        )


def main() -> None:
    args = parse_args()
    root_text = str(args.data_root) if args.data_root else os.environ.get("PVNET_DATA_ROOT", "").strip()
    if not root_text:
        raise RuntimeError("Set PVNET_DATA_ROOT or pass --data-root")
    try:
        month_start = pd.Timestamp(f"{args.month}-01", tz="UTC")
    except Exception as exc:
        raise ValueError(f"Invalid month {args.month!r}; expected YYYY-MM") from exc
    if month_start.strftime("%Y-%m") != args.month:
        raise ValueError(f"Invalid month {args.month!r}; expected YYYY-MM")
    month_end = month_start + pd.offsets.MonthBegin(1)
    data_root = Path(root_text).expanduser()
    manifest_path = data_root / MANIFEST_RELATIVE
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen top-10 manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    selected = manifest["selected_gsps"]
    gsp_ids = [int(row["gsp_id"]) for row in selected]
    if len(gsp_ids) != 10:
        raise ValueError(f"Expected 10 frozen GSPs in {manifest_path}; found {len(gsp_ids)}")

    month_tag = month_start.strftime("%Y_%m")
    output_dir = data_root / "scaleup_2020_satellite" / month_tag
    output_dir.mkdir(parents=True, exist_ok=True)
    output_store = output_dir / f"satellite_top10_{month_start:%Y_%m}_public_sampler.zarr"
    parts_dir = output_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    if output_store.exists():
        raise FileExistsError(f"Refusing to overwrite existing store: {output_store}")

    with DATA_CONFIG_PATH.open() as stream:
        sat_config = dict(yaml.safe_load(stream)["input_data"]["satellite"])
    channels = list(sat_config["channels"])
    if len(channels) != CHANNEL_COUNT:
        raise ValueError(f"Expected {CHANNEL_COUNT} configured channels; found {channels}")
    locations = [
        Location(x=float(row["longitude"]), y=float(row["latitude"]),
                 coord_system="lon_lat", id=int(row["gsp_id"]))
        for row in selected
    ]
    crop_config = SimpleNamespace(input_data=SimpleNamespace(satellite=SimpleNamespace(**sat_config)))
    required_times = pd.date_range(
        (month_start - pd.Timedelta(minutes=CONTEXT_MINUTES)).tz_localize(None),
        (month_end - pd.Timedelta(minutes=CONTEXT_MINUTES)).tz_localize(None),
        freq=SCAN,
    )
    source_url = PUBLIC_SATELLITE_TEMPLATE.format(year=month_start.year)
    print(f"Month: {month_start} to {month_end} UTC (exclusive)", flush=True)
    print(f"Required scans: {len(required_times)}; {required_times[0]} to {required_times[-1]} UTC", flush=True)
    print(f"Frozen GSP IDs: {gsp_ids}", flush=True)
    print(f"Opening public RSS archive: {source_url}", flush=True)

    public_ds = xr.open_zarr(source_url, consolidated=False, chunks=None,
                              storage_options={"token": "anon"})
    try:
        if len(public_ds.data_vars) != 1:
            raise ValueError(f"Expected one satellite array; found {list(public_ds.data_vars)}")
        source = public_ds[next(iter(public_ds.data_vars))]
        rename = {}
        if "time" in source.dims:
            rename["time"] = "time_utc"
        if "variable" in source.dims:
            rename["variable"] = "channel"
        source = source.rename(rename).sortby("time_utc").sortby("x_geostationary").sortby("y_geostationary")
        source = source.sel(channel=channels)
        add_alterate_coordinate_projections(locations, {"sat": source})

        x_coord, y_coord = source.x_geostationary.values, source.y_geostationary.values
        crop_indices = {}
        for location in locations:
            crop = slice_datasets_by_space({"sat": source}, location, crop_config)["sat"]
            shape = (crop.sizes["x_geostationary"], crop.sizes["y_geostationary"])
            if shape != (IMAGE_SIZE, IMAGE_SIZE):
                raise ValueError(f"GSP {location.id} crop is {shape}, expected 24x24")
            xi = pd.Index(x_coord).get_indexer(crop.x_geostationary.values)
            yi = pd.Index(y_coord).get_indexer(crop.y_geostationary.values)
            if (xi < 0).any() or (yi < 0).any():
                raise ValueError(f"Could not map GSP {location.id} crop to source-grid indices")
            crop_indices[int(location.id)] = (int(xi.min()), int(xi.max()) + 1,
                                               int(yi.min()), int(yi.max()) + 1)
            crop.close()

        x0 = min(v[0] for v in crop_indices.values())
        x1 = max(v[1] for v in crop_indices.values())
        y0 = min(v[2] for v in crop_indices.values())
        y1 = max(v[3] for v in crop_indices.values())
        mask = np.zeros((x1 - x0, y1 - y0), dtype=bool)
        for xa, xb, ya, yb in crop_indices.values():
            mask[xa - x0:xb - x0, ya - y0:yb - y0] = True
        spatial = source.isel(x_geostationary=slice(x0, x1), y_geostationary=slice(y0, y1))
        grid_x, grid_y = spatial.x_geostationary.values, spatial.y_geostationary.values
        spatial_mask = xr.DataArray(mask, dims=("x_geostationary", "y_geostationary"),
                                    coords={"x_geostationary": grid_x, "y_geostationary": grid_y})
        source_times = pd.DatetimeIndex(pd.to_datetime(source.time_utc.values))
        missing_times = required_times.difference(source_times)
        selected_times = required_times.intersection(source_times)
        if not len(selected_times):
            raise ValueError("No required scans found in the source archive")
        print(f"Available scans: {len(selected_times)}/{len(required_times)}; "
              f"missing scans preserved as gaps: {len(missing_times)}", flush=True)
        print(f"Sparse common box: {len(grid_x)} x {len(grid_y)} pixels", flush=True)
        area = source.attrs.get("area")
        if area is None:
            raise ValueError("Source satellite data has no area metadata")

        batches = [selected_times[i:i + BATCH_SIZE]
                   for i in range(0, len(selected_times), BATCH_SIZE)]
        for number, times in enumerate(batches, start=1):
            part_path = parts_dir / f"batch_{number:04d}.zarr"
            staging = Path(str(part_path) + ".building")
            if part_path.exists():
                if validate_part(part_path, times, grid_x, grid_y, gsp_ids):
                    print(f"[{number}/{len(batches)}] Reusing {part_path.name}", flush=True)
                    continue
                raise ValueError(f"Existing checkpoint mismatches requested run: {part_path}")
            if staging.exists():
                shutil.rmtree(staging)
            batch = (spatial.sel(time_utc=times.values)
                     .transpose("time_utc", "channel", "x_geostationary", "y_geostationary")
                     .where(spatial_mask).load())
            ds = batch.rename({"time_utc": "time", "channel": "variable"}).to_dataset(name="satellite_actual")
            ds.attrs["area"] = area
            ds.attrs["selected_gsp_ids"] = gsp_ids
            try:
                ds.to_zarr(staging, mode="w", consolidated=True, zarr_format=2,
                           encoding={"satellite_actual": {
                               "compressor": Blosc(cname="lz4", clevel=5, shuffle=Blosc.SHUFFLE),
                               "chunks": (1, CHANNEL_COUNT, min(IMAGE_SIZE, len(grid_x)),
                                          min(IMAGE_SIZE, len(grid_y))),
                               "_FillValue": np.nan,
                           }})
            finally:
                ds.close()
            staging.rename(part_path)
            if not validate_part(part_path, times, grid_x, grid_y, gsp_ids):
                raise ValueError(f"New checkpoint failed validation: {part_path}")
            print(f"[{number}/{len(batches)}] Saved scans through {times[-1]} UTC", flush=True)

        final_staging = Path(str(output_store) + ".building")
        if final_staging.exists():
            shutil.rmtree(final_staging)
        parts = [xr.open_zarr(parts_dir / f"batch_{i:04d}.zarr", consolidated=True)
                 for i in range(1, len(batches) + 1)]
        try:
            combined = xr.concat(parts, dim="time", data_vars="minimal", coords="minimal",
                                 compat="equals", join="exact")
            if not pd.DatetimeIndex(pd.to_datetime(combined.time.values)).equals(selected_times):
                raise ValueError("Concatenated checkpoint timestamps differ from source selection")
            combined.to_zarr(final_staging, mode="w", consolidated=True, zarr_format=2,
                             encoding={"satellite_actual": {
                                 "compressor": Blosc(cname="lz4", clevel=5, shuffle=Blosc.SHUFFLE),
                                 "chunks": (1, CHANNEL_COUNT, min(IMAGE_SIZE, len(grid_x)),
                                            min(IMAGE_SIZE, len(grid_y))),
                                 "_FillValue": np.nan,
                             }})
        except Exception:
            if final_staging.exists():
                shutil.rmtree(final_staging)
            raise
        finally:
            for part in parts:
                part.close()
        final_staging.rename(output_store)
    finally:
        public_ds.close()

    with open_sat_data(str(output_store)) as staged:
        expected_shape = (len(selected_times), CHANNEL_COUNT, len(grid_x), len(grid_y))
        if staged.shape != expected_shape:
            raise ValueError(f"Staged shape {staged.shape}, expected {expected_shape}")
    run_manifest = {
        "month": args.month, "source_url": source_url,
        "frozen_gsp_manifest": str(manifest_path), "selected_gsp_ids": gsp_ids,
        "month_start_utc": str(month_start), "month_end_exclusive_utc": str(month_end),
        "required_scan_count": len(required_times), "available_scan_count": len(selected_times),
        "missing_scan_count": len(missing_times), "missing_scans_utc": [str(x) for x in missing_times],
        "channels": channels, "crop_pixels_per_gsp": IMAGE_SIZE,
        "sparse_grid_shape_xy": [len(grid_x), len(grid_y)], "output_store": str(output_store),
    }
    manifest_out = output_dir / "run_manifest.json"
    manifest_out.write_text(json.dumps(run_manifest, indent=2) + "\n")
    print(f"Validated satellite store: {expected_shape}", flush=True)
    print(f"Run manifest: {manifest_out}", flush=True)
    print(f"Final store: {output_store}", flush=True)


if __name__ == "__main__":
    main()
