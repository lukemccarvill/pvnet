"""Stage June 2020 satellite scans on a shared sparse raster for the frozen top 10 GSPs."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import ocf_blosc2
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


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_CONFIG_PATH = REPO_ROOT / "Luke-ARC/configs/sampler_2020_8h_scaleup.yaml"
PUBLIC_SATELLITE_ZARR = (
    "gs://public-datasets-eumetsat-solar-forecasting/satellite/"
    "EUMETSAT/SEVIRI_RSS/v4/2020_nonhrv.zarr"
)
MONTH_START = pd.Timestamp("2020-06-01T00:00:00Z")
MONTH_END = pd.Timestamp("2020-07-01T00:00:00Z")
IMAGE_SIZE = 24
CHANNEL_COUNT = 11
BATCH_SIZE = 30


def validate_part(
    path: Path,
    expected_times: pd.DatetimeIndex,
    expected_x: np.ndarray,
    expected_y: np.ndarray,
    expected_gsp_ids: list[int],
) -> bool:
    """Check a saved frame batch's time and common spatial grid."""
    with xr.open_zarr(path, consolidated=True) as part:
        times = pd.DatetimeIndex(pd.to_datetime(part.time.values))
        da = part["satellite_actual"]
        expected_shape = (len(expected_times), CHANNEL_COUNT, len(expected_x), len(expected_y))
        return (
            times.equals(expected_times)
            and da.shape == expected_shape
            and tuple(da.dims) == ("time", "variable", "x_geostationary", "y_geostationary")
            and list(part.attrs.get("selected_gsp_ids", [])) == expected_gsp_ids
            and np.allclose(part.x_geostationary.values, expected_x, rtol=0, atol=1e-3)
            and np.allclose(part.y_geostationary.values, expected_y, rtol=0, atol=1e-3)
        )


def main() -> None:
    root_text = os.environ.get("PVNET_DATA_ROOT", "").strip()
    if not root_text:
        raise RuntimeError("Set PVNET_DATA_ROOT before submitting this job.")
    data_root = Path(root_text).expanduser()
    output_dir = data_root / "scaleup_2020_june"
    manifest_path = output_dir / "top10_gsp_latest_capacity.json"
    output_store = output_dir / "satellite_top10_june_2020_public_sampler.zarr"
    parts_dir = output_dir / "satellite_top10_june_2020_parts"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Run the PV_Live top-10 step first: {manifest_path}")
    if output_store.exists():
        raise FileExistsError(f"Refusing to overwrite {output_store}")
    manifest = json.loads(manifest_path.read_text())
    selected = manifest["selected_gsps"]
    selected_gsp_ids = [int(row["gsp_id"]) for row in selected]
    if len(selected) != 10:
        raise ValueError(f"Expected 10 selected GSPs in {manifest_path}, got {len(selected)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    parts_dir.mkdir(parents=True, exist_ok=True)

    with DATA_CONFIG_PATH.open() as stream:
        sampler = yaml.safe_load(stream)["input_data"]
    sat_config = dict(sampler["satellite"])
    channels = list(sat_config["channels"])
    if len(channels) != CHANNEL_COUNT:
        raise ValueError(f"Expected {CHANNEL_COUNT} non-HRV channels, got {channels}")
    locations = [
        Location(x=float(row["longitude"]), y=float(row["latitude"]), coord_system="lon_lat", id=int(row["gsp_id"]))
        for row in selected
    ]
    crop_config = SimpleNamespace(
        input_data=SimpleNamespace(satellite=SimpleNamespace(**sat_config))
    )
    required_times = pd.date_range(
        (MONTH_START - pd.Timedelta(minutes=30)).tz_localize(None),
        (MONTH_END - pd.Timedelta(minutes=30)).tz_localize(None),
        freq="5min",
    )
    print(f"Required June scan contexts: {len(required_times)}; {required_times[0]} to {required_times[-1]} UTC", flush=True)
    print(f"Selected GSP IDs: {[int(row['gsp_id']) for row in selected]}", flush=True)
    print(f"Opening public satellite source: {PUBLIC_SATELLITE_ZARR}", flush=True)

    public_ds = xr.open_zarr(
        PUBLIC_SATELLITE_ZARR,
        consolidated=False,
        chunks=None,
        storage_options={"token": "anon"},
    )
    try:
        if len(public_ds.data_vars) != 1:
            raise ValueError(f"Expected one source satellite array, found {list(public_ds.data_vars)}")
        source = public_ds[next(iter(public_ds.data_vars))]
        rename = {}
        if "time" in source.dims:
            rename["time"] = "time_utc"
        if "variable" in source.dims:
            rename["variable"] = "channel"
        source = source.rename(rename).sortby("time_utc").sortby("x_geostationary").sortby("y_geostationary")
        source = source.sel(channel=channels)
        add_alterate_coordinate_projections(locations, {"sat": source})

        x_coord = source.x_geostationary.values
        y_coord = source.y_geostationary.values
        crop_indices = {}
        for location in locations:
            crop = slice_datasets_by_space({"sat": source}, location, crop_config)["sat"]
            if (crop.sizes["x_geostationary"], crop.sizes["y_geostationary"]) != (IMAGE_SIZE, IMAGE_SIZE):
                raise ValueError(f"GSP {location.id} did not yield the configured 24x24 crop.")
            xi = pd.Index(x_coord).get_indexer(crop.x_geostationary.values)
            yi = pd.Index(y_coord).get_indexer(crop.y_geostationary.values)
            if (xi < 0).any() or (yi < 0).any():
                raise ValueError(f"Could not map GSP {location.id} crop to source satellite grid indices.")
            crop_indices[int(location.id)] = (int(xi.min()), int(xi.max()) + 1, int(yi.min()), int(yi.max()) + 1)
            crop.close()

        x0 = min(bounds[0] for bounds in crop_indices.values())
        x1 = max(bounds[1] for bounds in crop_indices.values())
        y0 = min(bounds[2] for bounds in crop_indices.values())
        y1 = max(bounds[3] for bounds in crop_indices.values())
        x_slice, y_slice = slice(x0, x1), slice(y0, y1)
        mask = np.zeros((x1 - x0, y1 - y0), dtype=bool)
        for xa, xb, ya, yb in crop_indices.values():
            mask[xa - x0:xb - x0, ya - y0:yb - y0] = True
        spatial = source.isel(x_geostationary=x_slice, y_geostationary=y_slice)
        grid_x = spatial.x_geostationary.values
        grid_y = spatial.y_geostationary.values
        spatial_mask = xr.DataArray(
            mask,
            dims=("x_geostationary", "y_geostationary"),
            coords={"x_geostationary": grid_x, "y_geostationary": grid_y},
        )
        source_times = pd.DatetimeIndex(pd.to_datetime(source.time_utc.values))
        missing_times = required_times.difference(source_times)
        selected_times = required_times.intersection(source_times)
        if not len(selected_times):
            raise ValueError("No source scans are available in the requested June 2020 period.")
        print(
            f"Satellite coverage: {len(selected_times)} available / {len(required_times)} required; "
            f"{len(missing_times)} missing scans remain gaps.",
            flush=True,
        )
        print(
            f"Shared sparse spatial box: {len(grid_x)} x {len(grid_y)} pixels; "
            f"stored data are retained only in the 10 separate 24x24 GSP patches.",
            flush=True,
        )
        area = source.attrs.get("area")
        if area is None:
            raise ValueError("The source satellite array has no area metadata.")

        batches = [selected_times[i:i + BATCH_SIZE] for i in range(0, len(selected_times), BATCH_SIZE)]
        for number, times in enumerate(batches, start=1):
            part_path = parts_dir / f"batch_{number:04d}.zarr"
            staging = Path(str(part_path) + ".building")
            if part_path.exists():
                if validate_part(part_path, times, grid_x, grid_y, selected_gsp_ids):
                    print(f"[{number}/{len(batches)}] Reusing {part_path.name}", flush=True)
                    continue
                raise ValueError(f"Existing satellite checkpoint does not match this run: {part_path}")
            if staging.exists():
                shutil.rmtree(staging)
            batch = (
                spatial.sel(time_utc=times.values)
                .transpose("time_utc", "channel", "x_geostationary", "y_geostationary")
                .where(spatial_mask)
                .load()
            )
            ds = batch.rename({"time_utc": "time", "channel": "variable"}).to_dataset(name="satellite_actual")
            ds.attrs["area"] = area
            ds.attrs["selected_gsp_ids"] = selected_gsp_ids
            try:
                ds.to_zarr(
                    staging,
                    mode="w",
                    consolidated=True,
                    zarr_format=2,
                    encoding={
                        "satellite_actual": {
                            "compressor": Blosc(cname="lz4", clevel=5, shuffle=Blosc.SHUFFLE),
                            "chunks": (1, CHANNEL_COUNT, min(IMAGE_SIZE, len(grid_x)), min(IMAGE_SIZE, len(grid_y))),
                            "_FillValue": np.nan,
                        }
                    },
                )
            finally:
                ds.close()
            staging.rename(part_path)
            if not validate_part(part_path, times, grid_x, grid_y, selected_gsp_ids):
                raise ValueError(f"New satellite checkpoint failed validation: {part_path}")
            print(f"[{number}/{len(batches)}] Saved {len(times)} scans through {times[-1]} UTC", flush=True)

        final_staging = Path(str(output_store) + ".building")
        if final_staging.exists():
            shutil.rmtree(final_staging)
        parts = [xr.open_zarr(parts_dir / f"batch_{i:04d}.zarr", consolidated=True) for i in range(1, len(batches) + 1)]
        try:
            combined = xr.concat(parts, dim="time", data_vars="minimal", coords="minimal", compat="equals", join="exact")
            combined_times = pd.DatetimeIndex(pd.to_datetime(combined.time.values))
            if not combined_times.equals(selected_times):
                raise ValueError("Satellite batches do not concatenate to the selected scan times.")
            combined.to_zarr(
                final_staging,
                mode="w",
                consolidated=True,
                zarr_format=2,
                encoding={
                    "satellite_actual": {
                        "compressor": Blosc(cname="lz4", clevel=5, shuffle=Blosc.SHUFFLE),
                        "chunks": (1, CHANNEL_COUNT, min(IMAGE_SIZE, len(grid_x)), min(IMAGE_SIZE, len(grid_y))),
                        "_FillValue": np.nan,
                    }
                },
            )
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
            raise ValueError(f"Staged satellite shape {staged.shape} differs from expected {expected_shape}")
        print(f"Validated shared top-10 satellite store: {staged.shape}", flush=True)
    print(f"Missing scans retained as gaps: {len(missing_times)}", flush=True)
    print(f"Final store: {output_store}", flush=True)


if __name__ == "__main__":
    main()
