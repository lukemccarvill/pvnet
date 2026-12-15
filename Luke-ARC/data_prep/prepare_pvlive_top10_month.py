"""Prepare one month's PV_Live targets for the already-frozen top-10 GSP cohort.

The job reads the June pilot's frozen manifest, fetches only one requested
calendar month plus sampler history/forecast context, and writes restartable
per-GSP CSV checkpoints and a sampler-compatible Zarr. Example:

    PVNET_DATA_ROOT=$DATA/pvnet python prepare_pvlive_top10_month.py --month 2020-07
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from prepare_june_2020_top10_pvlive import fetch_month


REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_MANIFEST_RELATIVE = Path(
    "scaleup_2020_june/top10_gsp_latest_capacity.json"
)
HISTORY_MINUTES = 120
FORECAST_MINUTES = 480
FREQUENCY = "30min"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", required=True, help="Calendar month as YYYY-MM, e.g. 2020-07")
    parser.add_argument("--data-root", type=Path, help="Defaults to PVNET_DATA_ROOT")
    return parser.parse_args()


def read_or_fetch(gsp: dict, start: pd.Timestamp, end: pd.Timestamp, checkpoint_dir: Path):
    gid = int(gsp["gsp_id"])
    csv_path = checkpoint_dir / f"gsp_{gid:03d}_outturn.csv"
    metadata_path = checkpoint_dir / f"gsp_{gid:03d}_outturn.json"
    if csv_path.exists() and metadata_path.exists():
        cached = pd.read_csv(csv_path, parse_dates=["datetime_gmt"])
        cached["datetime_gmt"] = pd.to_datetime(cached.datetime_gmt, utc=True)
        needed = {"datetime_gmt", "generation_mw", "capacity_mwp"}
        if needed.issubset(cached.columns) and cached.datetime_gmt.min() <= start and cached.datetime_gmt.max() >= end:
            print(f"Reusing cached PV_Live response for GSP {gid}", flush=True)
            return cached, json.loads(metadata_path.read_text())["api_source"]
        raise ValueError(f"Existing per-GSP cache does not cover this request: {csv_path}")

    frame, api_root = fetch_month(gid, str(gsp["gsp_name"]), start, end)
    temporary = csv_path.with_suffix(".csv.part")
    frame.to_csv(temporary, index=False)
    temporary.replace(csv_path)
    metadata_path.write_text(json.dumps({"gsp_id": gid, "api_source": api_root,
                                         "requested_start_utc": str(start),
                                         "requested_end_utc": str(end)}, indent=2) + "\n")
    return frame, api_root


def main() -> None:
    args = parse_args()
    data_root_text = str(args.data_root) if args.data_root else os.environ.get("PVNET_DATA_ROOT", "").strip()
    if not data_root_text:
        raise RuntimeError("Set PVNET_DATA_ROOT or pass --data-root")
    try:
        month_start = pd.Timestamp(f"{args.month}-01", tz="UTC")
    except Exception as exc:
        raise ValueError(f"Invalid --month {args.month!r}; expected YYYY-MM") from exc
    if month_start.strftime("%Y-%m") != args.month:
        raise ValueError(f"Invalid --month {args.month!r}; expected YYYY-MM")
    month_end = month_start + pd.offsets.MonthBegin(1)

    data_root = Path(data_root_text).expanduser()
    manifest_path = data_root / FROZEN_MANIFEST_RELATIVE
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen top-10 manifest not found: {manifest_path}")
    frozen = json.loads(manifest_path.read_text())
    gsps = frozen["selected_gsps"]
    if len(gsps) != 10:
        raise ValueError(f"Expected ten frozen GSPs in {manifest_path}; got {len(gsps)}")

    period_tag = month_start.strftime("%Y_%m")
    output_dir = data_root / "scaleup_2020_pvlive" / period_tag
    checkpoint_dir = output_dir / "per_gsp_cache"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    final_store = output_dir / f"pvlive_top10_{month_start:%Y_%m}_h120_f480.zarr"
    staging_store = Path(str(final_store) + ".building")
    if final_store.exists():
        raise FileExistsError(f"Refusing to overwrite existing store: {final_store}")

    request_start = month_start - pd.Timedelta(minutes=HISTORY_MINUTES)
    # t0s include month_end - 30 min; retain their full 8-hour target sequence.
    request_end = month_end - pd.Timedelta(minutes=30) + pd.Timedelta(minutes=FORECAST_MINUTES)
    expected = pd.date_range(request_start, request_end, freq=FREQUENCY)
    print(f"Frozen cohort: {[int(row['gsp_id']) for row in gsps]}", flush=True)
    print(f"Month origins: {month_start} to {month_end} (exclusive)", flush=True)
    print(f"PV_Live context: {request_start} to {request_end}; {len(expected)} half-hour rows", flush=True)

    generation = np.full((len(expected), len(gsps)), np.nan, dtype=np.float32)
    capacity = np.full_like(generation, np.nan)
    sources: dict[str, str] = {}
    coverage = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        futures = {
            pool.submit(read_or_fetch, row, request_start, request_end, checkpoint_dir): col
            for col, row in enumerate(gsps)
        }
        for future in concurrent.futures.as_completed(futures):
            col = futures[future]
            gsp = gsps[col]
            frame, api_root = future.result()
            gid = int(gsp["gsp_id"])
            sources[str(gid)] = api_root
            frame = frame.copy()
            frame["datetime_gmt"] = pd.to_datetime(frame.datetime_gmt, utc=True)
            frame = frame.sort_values("datetime_gmt").drop_duplicates("datetime_gmt", keep="last")
            aligned = frame.set_index("datetime_gmt").reindex(expected)
            generation[:, col] = pd.to_numeric(aligned.generation_mw, errors="coerce").to_numpy(np.float32)
            capacity[:, col] = pd.to_numeric(aligned.capacity_mwp, errors="coerce").to_numpy(np.float32)
            missing_times = expected.difference(pd.DatetimeIndex(frame.datetime_gmt))
            coverage.append({
                "rank": int(gsp["rank"]), "gsp_id": gid, "gsp_name": gsp["gsp_name"],
                "month": args.month, "rows_expected_with_context": len(expected),
                "rows_returned": len(frame), "missing_timestamps": len(missing_times),
                "missing_generation_values": int((~np.isfinite(generation[:, col])).sum()),
                "missing_capacity_values": int((~np.isfinite(capacity[:, col])).sum()),
                "api_source": api_root,
                "first_missing_utc": str(missing_times[0]) if len(missing_times) else "",
                "last_missing_utc": str(missing_times[-1]) if len(missing_times) else "",
            })
            print(f"PV_Live {len(coverage)}/10: GSP {gid} {gsp['gsp_name']}; "
                  f"missing timestamps={len(missing_times)}, missing generation="
                  f"{coverage[-1]['missing_generation_values']}", flush=True)

    coverage_path = output_dir / f"pvlive_top10_{month_start:%Y_%m}_coverage.csv"
    pd.DataFrame(coverage).sort_values("rank").to_csv(coverage_path, index=False)
    missing_capacity = np.isfinite(generation) & ~np.isfinite(capacity)
    if missing_capacity.any():
        raise ValueError(f"Missing effective capacity where generation exists; see {coverage_path}")

    ds = xr.Dataset(
        {
            "generation_mw": (("time_utc", "location_id"), generation),
            "capacity_mwp": (("time_utc", "location_id"), capacity),
        },
        coords={
            "time_utc": expected.tz_localize(None).to_numpy(),
            "location_id": np.asarray([int(row["gsp_id"]) for row in gsps], dtype=np.int32),
            "longitude": ("location_id", np.asarray([row["longitude"] for row in gsps], dtype=np.float64)),
            "latitude": ("location_id", np.asarray([row["latitude"] for row in gsps], dtype=np.float64)),
        },
        attrs={
            "generation_source": "PV_Live v4 GSP outturn API",
            "frozen_cohort_manifest": str(manifest_path),
            "month_start_utc": str(month_start), "month_end_exclusive_utc": str(month_end),
            "target_context_start_utc": str(request_start), "target_context_end_utc": str(request_end),
            "pvlive_api_sources": json.dumps(sources, sort_keys=True),
        },
    )
    ds["capacity_mwp"].attrs["note"] = "Historical PV_Live effective capacity_mwp; not installed-capacity proxy."
    try:
        if staging_store.exists():
            shutil.rmtree(staging_store)
        ds.to_zarr(staging_store, mode="w", consolidated=True, zarr_format=2)
        staging_store.rename(final_store)
    except Exception:
        if staging_store.exists():
            shutil.rmtree(staging_store)
        raise
    finally:
        ds.close()

    run_manifest = {
        "month": args.month, "frozen_cohort_manifest": str(manifest_path),
        "selected_gsps": gsps, "month_start_utc": str(month_start),
        "month_end_exclusive_utc": str(month_end), "target_context_start_utc": str(request_start),
        "target_context_end_utc": str(request_end), "generation_store": str(final_store),
        "coverage_csv": str(coverage_path), "api_sources": sources,
        "rows_expected_with_context": len(expected),
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n")
    print(f"Coverage report: {coverage_path}", flush=True)
    print(f"Generation/target store: {final_store}", flush=True)
    print(f"Run manifest: {output_dir / 'run_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
