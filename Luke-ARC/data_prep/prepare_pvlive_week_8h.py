"""Fetch and validate the June 2020 PV_Live target window for GSP 199."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr


REPO_ROOT = Path(__file__).resolve().parents[2]
WEEK_START = pd.Timestamp("2020-06-21T00:00:00Z")
WEEK_END = pd.Timestamp("2020-06-28T00:00:00Z")
GSP_ID = 199
API_ROOTS = ("https://api.pvlive.uk", "https://api.solar.sheffield.ac.uk")


def fetch(root: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fetch one GSP window, retrying transient errors."""
    params = {
        "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "extra_fields": "capacity_mwp",
    }
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            response = requests.get(
                f"{root}/pvlive/api/v4/gsp/{GSP_ID}", params=params, timeout=90
            )
            response.raise_for_status()
            payload = response.json()
            frame = pd.DataFrame(payload["data"], columns=payload["meta"])
            required = {"datetime_gmt", "generation_mw", "capacity_mwp"}
            if not required.issubset(frame.columns):
                raise ValueError(f"{root} lacks required fields {required - set(frame.columns)}")
            frame["datetime_gmt"] = pd.to_datetime(frame["datetime_gmt"], utc=True)
            for column in ("generation_mw", "capacity_mwp"):
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
            frame = frame.sort_values("datetime_gmt").drop_duplicates("datetime_gmt")
            if not np.isfinite(frame[["generation_mw", "capacity_mwp"]].to_numpy()).all():
                raise ValueError(f"{root} returned missing generation/capacity values")
            print(f"PV_Live source succeeded: {root}; rows={len(frame)}", flush=True)
            return frame.reset_index(drop=True)
        except (requests.RequestException, ValueError, KeyError) as exc:
            last_error = exc
            if attempt < 3:
                delay = 2 ** attempt
                print(f"{root} attempt {attempt + 1}/4 failed ({exc}); retry in {delay}s", flush=True)
                time.sleep(delay)
    raise RuntimeError(f"PV_Live request failed at {root}") from last_error


def main() -> None:
    root = os.environ.get("PVNET_DATA_ROOT", "").strip()
    if not root:
        raise RuntimeError("Set PVNET_DATA_ROOT before running this script.")
    output = Path(root) / "scaleup_2020_june" / "pvlive_gsp199_20200621_week_h120_f480.zarr"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")

    start = WEEK_START - pd.Timedelta(minutes=120)
    end = (WEEK_END - pd.Timedelta(minutes=30)) + pd.Timedelta(minutes=480)
    expected = pd.date_range(start, end, freq="30min")
    errors = []
    frame = None
    source = None
    for api_root in API_ROOTS:
        try:
            frame = fetch(api_root, start, end)
            source = api_root
            break
        except RuntimeError as exc:
            errors.append(str(exc))
    if frame is None:
        raise RuntimeError("Both PV_Live endpoints failed: " + " | ".join(errors))

    actual = pd.DatetimeIndex(frame["datetime_gmt"])
    missing = expected.difference(actual)
    unexpected = actual.difference(expected)
    if len(missing) or len(unexpected):
        raise ValueError(
            f"PV_Live coverage mismatch: expected {len(expected)} half-hour rows, got {len(actual)}; "
            f"missing={missing[:10].tolist()}, unexpected={unexpected[:10].tolist()}"
        )
    if (frame["capacity_mwp"] <= 0).any():
        raise ValueError("PV_Live capacity_mwp contains non-positive values.")

    import ocf_data_sampler
    from pyproj import Transformer

    location_file = (
        Path(ocf_data_sampler.__file__).parent
        / "gsp_location_data_legacy_format" / "uk_gsp_locations_20250109.csv"
    )
    locations = pd.read_csv(location_file)
    location = locations.loc[locations["gsp_id"].eq(GSP_ID)]
    if len(location) != 1:
        raise LookupError(f"Could not resolve GSP {GSP_ID} in {location_file}")
    row = location.iloc[0]
    lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(
        float(row["x_osgb"]), float(row["y_osgb"])
    )
    ds = xr.Dataset(
        {
            "generation_mw": (("time_utc", "location_id"), frame["generation_mw"].to_numpy(np.float32)[:, None]),
            "capacity_mwp": (("time_utc", "location_id"), frame["capacity_mwp"].to_numpy(np.float32)[:, None]),
        },
        coords={
            "time_utc": ("time_utc", frame["datetime_gmt"].dt.tz_localize(None).to_numpy()),
            "location_id": ("location_id", np.array([GSP_ID], dtype=np.int32)),
            "longitude": ("location_id", np.array([lon], dtype=np.float64)),
            "latitude": ("location_id", np.array([lat], dtype=np.float64)),
        },
    )
    ds["capacity_mwp"].attrs["source"] = f"PV_Live effective capacity_mwp via {source}"
    ds.to_zarr(output, mode="w", consolidated=True, zarr_format=2)
    print(f"Saved {len(expected)} validated rows: {output}", flush=True)
    print(f"Window: {start} to {end} UTC; GSP {GSP_ID} ({row['gsp_name']}); coordinates={lat:.5f}, {lon:.5f}", flush=True)


if __name__ == "__main__":
    main()
