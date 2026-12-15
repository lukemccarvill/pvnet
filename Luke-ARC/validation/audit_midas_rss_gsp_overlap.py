"""Join cached MIDAS hourly GHI, RSS scan availability, and pilot GSPs.

This is a lightweight local audit; it reads the already-downloaded MIDAS
station-year CSVs and the RSS missing-timestamp JSON produced by
``audit_satellite_time_coverage.py``. It does not access ARC or download data.

MIDAS availability at a half-hourly origin is defined as the latest finite,
version-1, one-hour GHI observation at or before the origin, no more than
60 minutes old. Station distance is descriptive only and does not filter
stations or origins. This is an explicit preliminary alignment rule, not yet
a validated operational input policy.
"""

from __future__ import annotations

import calendar
import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
MIDAS_CACHE = ROOT / "Luke/met-office-data/midas_2020_cache"
METADATA_PATH = MIDAS_CACHE / "station-metadata.csv"
SAT_AUDIT = ROOT / "Luke/data/to_gitignore/satellite_audit"
GSP_MANIFEST = ROOT / "Luke-ARC/results/june_2020_top10_8h_20261204T110628Z/top10_gsp_manifest.json"
OUTPUT = ROOT / "Luke/data/to_gitignore/overlap_audit"
MAX_GHI_AGE = pd.Timedelta(minutes=60)
YEARS = (2020, 2021)


def parse_observation_file(path: Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    header = next((i for i, line in enumerate(lines)
                   if line.startswith("ob_") and "glbl_irad_amt" in line.split(",")), None)
    if header is None:
        return pd.DataFrame()
    df = pd.read_csv(path, skiprows=header, low_memory=False)
    time_col = next((c for c in ("ob_end_time", "ob_time") if c in df), None)
    if time_col is None or "glbl_irad_amt" not in df:
        return pd.DataFrame()
    version = pd.to_numeric(df.get("version_num"), errors="coerce")
    duration = pd.to_numeric(df.get("ob_hour_count"), errors="coerce")
    keep = version.eq(1) & duration.eq(1)
    result = pd.DataFrame({
        "timestamp": pd.to_datetime(df[time_col], errors="coerce"),
        "ghi": pd.to_numeric(df["glbl_irad_amt"], errors="coerce"),
        "qc": df.get("glbl_irad_amt_q", pd.Series(index=df.index, dtype="object")),
    })
    result = result.loc[keep & result.timestamp.notna() & result.ghi.notna()]
    return result[result.timestamp.dt.minute.eq(0)]


def load_stations() -> tuple[dict[str, pd.DatetimeIndex], pd.DataFrame]:
    parts: dict[str, list[pd.DataFrame]] = {}
    for path in MIDAS_CACHE.glob("*/qc-version-*/midas-open*_*_202[01].csv"):
        station_id = path.parent.parent.name
        if not re.fullmatch(r"\d+", station_id):
            continue
        frame = parse_observation_file(path)
        if not frame.empty:
            parts.setdefault(station_id, []).append(frame)
    if not parts:
        raise FileNotFoundError(f"No parsed MIDAS station files found under {MIDAS_CACHE}")

    station_times = {}
    month_rows = []
    for station_id, frames in parts.items():
        df = pd.concat(frames, ignore_index=True).drop_duplicates("timestamp", keep="last")
        times = pd.DatetimeIndex(df.timestamp.sort_values().unique())
        station_times[station_id] = times
        for year in YEARS:
            for month in range(1, 13):
                start = pd.Timestamp(year=year, month=month, day=1)
                end = start + pd.offsets.MonthBegin(1)
                expected = calendar.monthrange(year, month)[1] * 24
                count = int(((df.timestamp >= start) & (df.timestamp < end)).sum())
                month_rows.append({"station_id": station_id, "year": year, "month": month,
                                   "ghi_hours": count, "expected_hours": expected,
                                   "ghi_coverage": count / expected})

    lines = METADATA_PATH.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    header_idx = None
    for i, line in enumerate(lines):
        try:
            cols = {c.strip().lstrip("\ufeff") for c in next(csv.reader([line]))}
        except (csv.Error, StopIteration):
            continue
        if {"src_id", "station_latitude", "station_longitude"}.issubset(cols):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(f"Could not identify MIDAS metadata CSV header in {METADATA_PATH}")
    meta = pd.read_csv(METADATA_PATH, skiprows=header_idx, engine="python")
    meta["station_id"] = meta.src_id.astype(str).str.extract(r"(\d+)")[0]
    meta["latitude"] = pd.to_numeric(meta.station_latitude, errors="coerce")
    meta["longitude"] = pd.to_numeric(meta.station_longitude, errors="coerce")
    name_col = next((c for c in ("station_name", "src_name", "name") if c in meta), None)
    meta["station_name"] = meta[name_col].astype(str) if name_col else meta.station_id
    meta = meta.dropna(subset=["station_id", "latitude", "longitude"]).drop_duplicates("station_id", keep="last")
    return station_times, meta.merge(pd.DataFrame(month_rows), on="station_id", how="left")


def haversine_km(lon1: float, lat1: float, lon2: np.ndarray, lat2: np.ndarray) -> np.ndarray:
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def main() -> None:
    for path in (METADATA_PATH, GSP_MANIFEST, SAT_AUDIT / "satellite_missing_scans_2020.json",
                 SAT_AUDIT / "satellite_missing_scans_2021.json"):
        if not path.exists():
            raise FileNotFoundError(path)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    station_times, metadata = load_stations()
    monthly = metadata.drop_duplicates(["station_id", "year", "month"])
    manifest = json.loads(GSP_MANIFEST.read_text())
    gsps = manifest["selected_gsps"]
    missing_by_year = {year: json.loads((SAT_AUDIT / f"satellite_missing_scans_{year}.json").read_text())
                       for year in YEARS}

    distance_rows, summary_rows = [], []
    station_meta = metadata.drop_duplicates("station_id").set_index("station_id")
    for gsp in gsps:
        gid = int(gsp["gsp_id"])
        distances = haversine_km(float(gsp["longitude"]), float(gsp["latitude"]),
                                 station_meta.longitude.to_numpy(), station_meta.latitude.to_numpy())
        # Do not exclude stations based on distance. Keep each station's
        # distance to this GSP in the separate diagnostic table only.
        usable_station_ids = station_meta.index.astype(str).tolist()
        for sid, dist in zip(station_meta.index.astype(str), distances):
            distance_rows.append({"gsp_id": gid, "gsp_name": gsp["gsp_name"], "station_id": sid,
                                  "station_name": station_meta.loc[sid, "station_name"],
                                  "distance_km": float(dist)})
        for year in YEARS:
            for month in range(1, 13):
                start = pd.Timestamp(year=year, month=month, day=1)
                end = start + pd.offsets.MonthBegin(1)
                # Exclude the first 30-min origin because its 7-frame context
                # begins in the previous month; all dates remain UTC-naive as
                # represented in the archive and MIDAS audit.
                origins = pd.date_range(start + pd.Timedelta(minutes=30), end - pd.Timedelta(minutes=30), freq="30min")
                missing_ns = pd.DatetimeIndex(
                    pd.to_datetime(missing_by_year[year][f"{year}-{month:02d}"])
                ).as_unit("ns").asi8
                origin_ns = origins.as_unit("ns").asi8
                # A sampler origin is RSS-valid only if every scan in its
                # seven-frame t0-30..t0 context exists.
                sat_ok = np.ones(len(origins), dtype=bool)
                for offset in range(-6, 1):
                    sat_ok &= ~np.isin(origin_ns + offset * pd.Timedelta(minutes=5).value, missing_ns)
                monthly_station_ids = []
                for sid in usable_station_ids:
                    times = station_times.get(sid, pd.DatetimeIndex([]))
                    if ((times >= start) & (times < end)).any():
                        monthly_station_ids.append(sid)
                midas_ok = np.zeros(len(origins), dtype=bool)
                for sid in monthly_station_ids:
                    times_ns = station_times[sid].as_unit("ns").asi8
                    idx = np.searchsorted(times_ns, origins.as_unit("ns").asi8, side="right") - 1
                    valid = idx >= 0
                    age = np.full(len(origins), np.iinfo(np.int64).max, dtype=np.int64)
                    age[valid] = origins.as_unit("ns").asi8[valid] - times_ns[idx[valid]]
                    midas_ok |= age <= MAX_GHI_AGE.value
                common = sat_ok & midas_ok
                summary_rows.append({
                    "year": year, "month": month, "gsp_id": gid, "gsp_name": gsp["gsp_name"],
                    "stations_with_any_monthly_GHI_any_distance": len(monthly_station_ids),
                    "stations_with_80pct_monthly_GHI_any_distance": int(
                        ((monthly.station_id.isin(usable_station_ids))
                         & (monthly.year.eq(year)) & (monthly.month.eq(month))
                         & (monthly.ghi_coverage.ge(0.8))).sum()
                    ),
                    "nearest_station_distance_km": float(distances.min()),
                    "candidate_origins": len(origins), "rss_valid_origins": int(sat_ok.sum()),
                    "midas_valid_origins": int(midas_ok.sum()), "rss_and_midas_origins": int(common.sum()),
                    "joint_origin_fraction": float(common.mean()) if len(common) else 0.0,
                    "station_ids_with_month_data": ";".join(monthly_station_ids),
                })

    pd.DataFrame(distance_rows).to_csv(OUTPUT / "top10_midas_station_distances.csv", index=False)
    result = pd.DataFrame(summary_rows)
    result.to_csv(OUTPUT / "top10_midas_rss_monthly_overlap.csv", index=False)
    summary = (result.groupby(["year", "month"], as_index=False)
               .agg(gsps_with_any_GHI_station=("stations_with_any_monthly_GHI_any_distance", lambda s: int((s > 0).sum())),
                    median_stations_with_month_data=("stations_with_any_monthly_GHI_any_distance", "median"),
                    median_joint_origins=("rss_and_midas_origins", "median"),
                    minimum_joint_origins=("rss_and_midas_origins", "min"),
                    mean_joint_fraction=("joint_origin_fraction", "mean")))
    summary.to_csv(OUTPUT / "top10_midas_rss_month_summary.csv", index=False)
    # Export a location-agnostic source mask for joining with ARC-side UKV and
    # PV_Live masks. Distance remains outside the eligibility calculation.
    origin_rows = []
    for year in YEARS:
        missing_ns = pd.DatetimeIndex(
            pd.to_datetime(missing_by_year[year][f"{year}-full"])
        ).as_unit("ns").asi8
        origins = pd.date_range(f"{year}-01-01 00:00", f"{year}-12-31 23:30", freq="30min")
        origin_ns = origins.as_unit("ns").asi8
        rss_valid = np.ones(len(origins), dtype=bool)
        for offset in range(-6, 1):
            rss_valid &= ~np.isin(origin_ns + offset * pd.Timedelta(minutes=5).value, missing_ns)
        n_fresh = np.zeros(len(origins), dtype=np.int16)
        for times in station_times.values():
            times_ns = times.as_unit("ns").asi8
            idx = np.searchsorted(times_ns, origin_ns, side="right") - 1
            valid = idx >= 0
            age = np.full(len(origins), np.iinfo(np.int64).max, dtype=np.int64)
            age[valid] = origin_ns[valid] - times_ns[idx[valid]]
            n_fresh += age <= MAX_GHI_AGE.value
        origin_rows.append(pd.DataFrame({
            "t0": origins, "midas_valid_any_station": n_fresh > 0,
            "midas_stations_fresh": n_fresh, "rss_valid_7frame_context": rss_valid,
        }))
    pd.concat(origin_rows, ignore_index=True).to_csv(OUTPUT / "midas_rss_origin_mask.csv", index=False)
    print(summary.to_string(index=False))
    print(f"\nDetailed reports: {OUTPUT}")
    print("UKV/PV_Live validity is not included: provide per-origin coverage masks before selecting final splits.")


if __name__ == "__main__":
    main()
