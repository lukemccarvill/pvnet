"""Build compact retrospective MIDAS station features for frozen origins.

This is a retrospective experiment feature builder, not a real-time archive
reconstruction. It uses highest-QC-version files, version_num=1, hourly rows,
and permits records whose Met Office receipt stamp is after the origin.
Receipt lag is retained for reporting. QC flags are retained and printed for
review; this script does not guess their meanings.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = ROOT / "Luke/met-office-data/midas_2020_cache"
DEFAULT_ORIGINS = ROOT / "Luke-ARC/results/three_month_top10_job_9687993/selected_origins.csv"
DEFAULT_GSP_MANIFEST = ROOT / "Luke-ARC/results/june_2020_top10_8h_20261204T110628Z/top10_gsp_manifest.json"
DEFAULT_METADATA = DEFAULT_CACHE / "station-metadata.csv"


def read_station_file(path: Path, station_id: str) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    header_idx = next((i for i, line in enumerate(lines)
                       if line.startswith("ob_") and "glbl_irad_amt" in line.split(",")), None)
    if header_idx is None:
        return pd.DataFrame()
    frame = pd.read_csv(path, skiprows=header_idx, low_memory=False)
    if not {"ob_end_time", "glbl_irad_amt", "version_num", "ob_hour_count"}.issubset(frame):
        return pd.DataFrame()
    frame["ob_end_time"] = pd.to_datetime(frame.ob_end_time, errors="coerce")
    frame["release_time"] = pd.to_datetime(frame.get("meto_stmp_time"), errors="coerce")
    frame["ghi_kj_m2"] = pd.to_numeric(frame.glbl_irad_amt, errors="coerce")
    frame["version_num"] = pd.to_numeric(frame.version_num, errors="coerce")
    frame["ob_hour_count"] = pd.to_numeric(frame.ob_hour_count, errors="coerce")
    frame["station_id"] = station_id
    # BADC-CSV represents QC codes as integers in some rows and blank strings
    # in others. Normalize to nullable strings so Arrow can write one column.
    frame["qc_flag"] = frame.get("glbl_irad_amt_q", pd.Series(index=frame.index, dtype="string")).astype("string")
    keep = frame.version_num.eq(1) & frame.ob_hour_count.eq(1)
    keep &= frame.ob_end_time.notna() & frame.release_time.notna() & frame.ghi_kj_m2.notna()
    return frame.loc[keep, ["station_id", "ob_end_time", "release_time", "ghi_kj_m2", "qc_flag"]]


def load_metadata(path: Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    idx = next(i for i, line in enumerate(lines)
               if {"src_id", "station_latitude", "station_longitude"}.issubset(set(line.split(","))))
    meta = pd.read_csv(path, skiprows=idx, engine="python")
    meta["station_id"] = meta.src_id.astype(str).str.extract(r"(\d+)")[0].str.zfill(5)
    meta["latitude"] = pd.to_numeric(meta.station_latitude, errors="coerce")
    meta["longitude"] = pd.to_numeric(meta.station_longitude, errors="coerce")
    return meta.dropna(subset=["station_id", "latitude", "longitude"]).drop_duplicates("station_id", keep="last")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--origins", type=Path, default=DEFAULT_ORIGINS)
    parser.add_argument("--gsp-manifest", type=Path, default=DEFAULT_GSP_MANIFEST)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-age-hours", type=float, default=3.0)
    parser.add_argument("--min-station-coverage", type=float, default=0.10,
                        help="Minimum non-null hourly GHI fraction over pilot dates")
    parser.add_argument("--k-nearest", type=int, default=8)
    args = parser.parse_args()
    for path in (args.cache, args.origins, args.gsp_manifest, args.metadata):
        if not path.exists():
            raise FileNotFoundError(path)

    origins = pd.read_csv(args.origins, parse_dates=["t0_utc"])
    origins["t0_utc"] = pd.to_datetime(origins.t0_utc, utc=True).dt.tz_localize(None)
    origins["gsp_id"] = origins.gsp_id.astype(int)
    gsps = json.loads(args.gsp_manifest.read_text())["selected_gsps"]
    gsp_table = pd.DataFrame(gsps)
    gsp_table["gsp_id"] = gsp_table.gsp_id.astype(int)
    station_meta = load_metadata(args.metadata)

    pieces = []
    for path in sorted(args.cache.glob("*/qc-version-*/midas-open*_*_202[01].csv")):
        station_id = path.parent.parent.name
        if not re.fullmatch(r"\d+", station_id):
            continue
        frame = read_station_file(path, station_id.zfill(5))
        if not frame.empty:
            pieces.append(frame)
    if not pieces:
        raise RuntimeError(f"No MIDAS hourly GHI parsed from {args.cache}")
    observations = pd.concat(pieces, ignore_index=True)
    observations = observations.sort_values(["station_id", "ob_end_time", "release_time"])
    observations = observations.drop_duplicates(["station_id", "ob_end_time"], keep="last")
    print("QC classes retained (not yet interpreted):")
    print(observations.qc_flag.astype(str).value_counts(dropna=False).head(20).to_string())

    pilot_start = origins.t0_utc.min().floor("h")
    pilot_end = origins.t0_utc.max().ceil("h") + pd.Timedelta(hours=1)
    pilot_obs = observations[observations.ob_end_time.between(pilot_start, pilot_end, inclusive="left")]
    expected_hours = max(1, int((pilot_end - pilot_start).total_seconds() // 3600))
    station_coverage = pilot_obs.groupby("station_id").ghi_kj_m2.count() / expected_hours
    reporting_station_ids = set(station_coverage[station_coverage >= args.min_station_coverage].index)
    station_meta = station_meta[station_meta.station_id.isin(reporting_station_ids)].copy()
    print(f"Stations meeting >= {args.min_station_coverage:.0%} raw pilot-period GHI coverage: {len(station_meta)}")
    max_age = pd.Timedelta(hours=args.max_age_hours)
    rows = []
    for gsp in gsp_table.itertuples(index=False):
        gid = int(gsp.gsp_id)
        lat0, lon0 = float(gsp.latitude), float(gsp.longitude)
        # local tangent approximation adequate for station-level regional offsets
        candidates = station_meta.copy()
        candidates["east_km"] = (candidates.longitude - lon0) * 111.32 * np.cos(np.deg2rad(lat0))
        candidates["north_km"] = (candidates.latitude - lat0) * 111.32
        candidates["distance_km"] = np.hypot(candidates.east_km, candidates.north_km)
        candidates = candidates.sort_values("distance_km").head(args.k_nearest)
        station_ids = set(candidates.station_id)
        obs = observations[observations.station_id.isin(station_ids)].sort_values("ob_end_time")
        for origin in origins[origins.gsp_id.eq(gid)].itertuples(index=False):
            t0 = origin.t0_utc
            # Research policy: include records by observation time even if
            # meto_stmp_time is later than t0; retain release lag for analysis.
            available = obs[(obs.ob_end_time <= t0)
                            & (obs.ob_end_time >= t0 - max_age)]
            latest = available.drop_duplicates("station_id", keep="last")
            for station in candidates.itertuples(index=False):
                value = latest[latest.station_id.eq(station.station_id)]
                found = not value.empty
                record = value.iloc[-1] if found else None
                rows.append({
                    "split": origin.split, "month": origin.month, "gsp_id": gid,
                    "t0_utc": t0.isoformat(), "station_id": station.station_id,
                    "latitude": station.latitude, "longitude": station.longitude,
                    "east_km": station.east_km, "north_km": station.north_km,
                    "distance_km": station.distance_km,
                    "ghi_kj_m2": float(record.ghi_kj_m2) if found else np.nan,
                    "ghi_w_m2_hourly_mean": float(record.ghi_kj_m2) / 3.6 if found else np.nan,
                    "ob_end_time": record.ob_end_time.isoformat() if found else "",
                    "release_time": record.release_time.isoformat() if found else "",
                    "age_minutes": (t0 - record.ob_end_time).total_seconds() / 60 if found else np.nan,
                    "release_lag_minutes": (record.release_time - record.ob_end_time).total_seconds() / 60 if found else np.nan,
                    "receipt_after_origin_minutes": (record.release_time - t0).total_seconds() / 60 if found else np.nan,
                    "qc_flag": record.qc_flag if found else "",
                    "valid": found,
                })
    feature_table = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    feature_table.to_parquet(args.output_dir / "midas_station_features.parquet", index=False)
    summary = (feature_table.groupby(["split", "gsp_id", "t0_utc"], as_index=False)
               .agg(valid_stations=("valid", "sum"), nearest_candidate_km=("distance_km", "min")))
    valid_dist = feature_table[feature_table.valid].groupby(["split", "gsp_id", "t0_utc"]).distance_km.min()
    summary["nearest_valid_km"] = [valid_dist.get((r.split, r.gsp_id, r.t0_utc), np.nan)
                                   for r in summary.itertuples(index=False)]
    summary.to_csv(args.output_dir / "midas_station_coverage.csv", index=False)
    manifest = {
        "max_age_hours": args.max_age_hours,
        "min_station_coverage": args.min_station_coverage,
        "k_nearest": args.k_nearest,
        "selection_rule": "latest hourly GHI ending at/before t0 and no more than max_age old; late receipt timestamps are allowed",
        "qc_rule": "highest-qc-version files selected by cache path; version_num=1 and ob_hour_count=1; QC codes retained, not interpreted/filtered",
        "time_rule": "naive MIDAS timestamps interpreted as GMT per CEDA Met Office Surface Data Users Guide",
        "units": "GHI amount kJ/m2 per hour; derived hourly mean W/m2 = kJ/m2 / 3.6",
        "warning": "retrospective feature selection deliberately includes values with meto_stmp_time after t0; archive may contain later corrections",
    }
    (args.output_dir / "midas_feature_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(summary.groupby(["split"]).valid_stations.agg(["count", "mean", "min"]).to_string())
    print(f"Saved feature table and reports under {args.output_dir}")


if __name__ == "__main__":
    main()
