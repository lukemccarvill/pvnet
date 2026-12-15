"""Freeze provisional June-train/July-validation/August-test origin lists.

Intersect the real PVNet sampler-valid origins with the preliminary global
RSS/MIDAS mask, then purge late train/validation origins so adjacent splits are
separated by more than the 8-hour forecast horizon. This is a plumbing-pilot
manifest; the MIDAS QC/time rule is still provisional.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd


MONTHS = ("2020_06", "2020_07", "2020_08")
SPLIT_BY_MONTH = {"2020_06": "train", "2020_07": "validation", "2020_08": "test"}
FREQUENCY = pd.Timedelta(minutes=30)
FORECAST_HORIZON = pd.Timedelta(hours=8)
STRICT_EMBARGO = FORECAST_HORIZON + FREQUENCY


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="Defaults to PVNET_DATA_ROOT.")
    parser.add_argument(
        "--midas-rss-mask", type=Path,
        help="Defaults to $PVNET_DATA_ROOT/coverage_audit/midas_rss_origin_mask.csv.",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="Defaults to $PVNET_DATA_ROOT/coverage_audit/three_month_pilot_split.",
    )
    return parser.parse_args()


def parse_boolean(series: pd.Series, column: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    normalized = series.astype(str).str.strip().str.lower()
    unknown = ~normalized.isin({"true", "false", "1", "0"})
    if unknown.any():
        raise ValueError(f"Unexpected values in boolean column {column}: {series[unknown].unique()[:5]}")
    return normalized.isin({"true", "1"})


def load_sampler_origins(data_root: Path) -> pd.DataFrame:
    frames = []
    for month in MONTHS:
        path = data_root / "coverage_audit" / "raster_value_checks" / month / "sampler_valid_origins.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing sampler-valid origin list: {path}")
        frame = pd.read_csv(path)
        required = {"month", "gsp_id", "t0_utc"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        frame["gsp_id"] = pd.to_numeric(frame["gsp_id"], errors="raise").astype(int)
        frame["t0"] = pd.to_datetime(frame["t0_utc"], utc=True).dt.tz_localize(None)
        frame["month"] = month
        frames.append(frame[["month", "gsp_id", "t0"]])
    result = pd.concat(frames, ignore_index=True)
    duplicates = result.duplicated(["month", "gsp_id", "t0"], keep=False)
    if duplicates.any():
        raise ValueError(f"Duplicate sampler-valid origins found:\n{result.loc[duplicates].head()}")
    return result


def load_source_mask(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing RSS/MIDAS origin mask: {path}")
    mask = pd.read_csv(path)
    required = {"t0", "midas_valid_any_station", "rss_valid_7frame_context"}
    missing = required - set(mask.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    mask["t0"] = pd.to_datetime(mask["t0"], utc=True).dt.tz_localize(None)
    for column in ("midas_valid_any_station", "rss_valid_7frame_context"):
        mask[column] = parse_boolean(mask[column], column)
    duplicates = mask.duplicated("t0", keep=False)
    if duplicates.any():
        raise ValueError(f"RSS/MIDAS mask has duplicate t0 values:\n{mask.loc[duplicates].head()}")
    return mask[["t0", "midas_valid_any_station", "rss_valid_7frame_context"]]


def origin_text(value: pd.Timestamp | None) -> str | None:
    return value.isoformat() if value is not None else None


def main() -> None:
    args = parse_args()
    root_text = str(args.data_root) if args.data_root else os.environ.get("PVNET_DATA_ROOT", "").strip()
    if not root_text:
        raise RuntimeError("Set PVNET_DATA_ROOT or pass --data-root")
    data_root = Path(root_text).expanduser().resolve()
    mask_path = args.midas_rss_mask or data_root / "coverage_audit" / "midas_rss_origin_mask.csv"
    output_dir = args.output_dir or data_root / "coverage_audit" / "three_month_pilot_split"
    output_dir.mkdir(parents=True, exist_ok=True)

    sampler = load_sampler_origins(data_root)
    frozen_gsp_manifest = data_root / "scaleup_2020_june" / "top10_gsp_latest_capacity.json"
    manifest_gsp_ids = {
        int(row["gsp_id"])
        for row in json.loads(frozen_gsp_manifest.read_text())["selected_gsps"]
    }
    sampler_gsp_ids = set(sampler["gsp_id"].unique().astype(int).tolist())
    if sampler_gsp_ids != manifest_gsp_ids:
        raise ValueError(
            f"Sampler-valid origin GSPs {sorted(sampler_gsp_ids)} do not match "
            f"frozen cohort {sorted(manifest_gsp_ids)}"
        )
    source_mask = load_source_mask(mask_path)
    joined = sampler.merge(source_mask, on="t0", how="left", validate="many_to_one", indicator=True)
    unmatched = joined["_merge"] != "both"
    if unmatched.any():
        examples = joined.loc[unmatched, "t0"].drop_duplicates().head().astype(str).tolist()
        raise ValueError(f"Sampler origins missing from the RSS/MIDAS mask; example t0s: {examples}")
    joined = joined.drop(columns="_merge")
    joined["rss_valid"] = joined["rss_valid_7frame_context"]
    joined["midas_valid"] = joined["midas_valid_any_station"]
    joined["all_sources_valid"] = joined["rss_valid"] & joined["midas_valid"]
    joined["split"] = joined["month"].map(SPLIT_BY_MONTH)
    joined["selected"] = joined["all_sources_valid"]
    joined["embargoed"] = False

    # For a half-hour origin grid, requiring adjacent partitions to be strictly
    # more than 8 hours apart means dropping the final 8.5 hours in train/val.
    boundaries = {
        "train": pd.Timestamp("2020-07-01 00:00:00"),
        "validation": pd.Timestamp("2020-08-01 00:00:00"),
    }
    for left_split, boundary in boundaries.items():
        cutoff = boundary - STRICT_EMBARGO
        purge = (joined["split"] == left_split) & (joined["t0"] > cutoff)
        joined.loc[purge, "embargoed"] = joined.loc[purge, "all_sources_valid"]
        joined.loc[purge, "selected"] = False

    gsp_ids = sorted(joined["gsp_id"].unique().astype(int).tolist())
    summaries: list[dict[str, Any]] = []
    selected_rows = joined.loc[joined["selected"]].copy()
    for gid in gsp_ids:
        gsp_rows = joined[joined["gsp_id"] == gid]
        chosen = selected_rows[selected_rows["gsp_id"] == gid]
        split_stats: dict[str, Any] = {}
        ordered = []
        for split in ("train", "validation", "test"):
            split_times = pd.DatetimeIndex(chosen.loc[chosen["split"] == split, "t0"]).sort_values()
            if not len(split_times):
                raise ValueError(f"GSP {gid} has no selected origins in {split}")
            split_stats[split] = {
                "origin_count": int(len(split_times)),
                "first_origin_utc": origin_text(split_times[0]),
                "last_origin_utc": origin_text(split_times[-1]),
            }
            ordered.append(split_times)
        for left, right, left_name, right_name in zip(
            ordered, ordered[1:], ("train", "validation"), ("validation", "test")
        ):
            gap = right[0] - left[-1]
            if gap <= FORECAST_HORIZON:
                raise ValueError(
                    f"GSP {gid} {left_name}/{right_name} gap is {gap}; "
                    f"must exceed {FORECAST_HORIZON}"
                )
        summaries.append({
            "gsp_id": gid,
            "sampler_valid_origins": int(len(gsp_rows)),
            "all_sources_valid_before_embargo": int(gsp_rows["all_sources_valid"].sum()),
            "embargoed_origins": int(gsp_rows["embargoed"].sum()),
            "splits": split_stats,
        })

    csv_path = output_dir / "three_month_origin_split.csv"
    selected_path = output_dir / "three_month_selected_origins.csv"
    manifest_path = output_dir / "three_month_split_manifest.json"
    joined.sort_values(["t0", "gsp_id"]).to_csv(csv_path, index=False)
    selected_rows[["month", "split", "t0", "gsp_id"]].sort_values(
        ["split", "t0", "gsp_id"]
    ).rename(columns={"t0": "t0_utc"}).to_csv(selected_path, index=False)
    manifest = {
        "purpose": "provisional three-month train/validation/test plumbing pilot",
        "months": {"train": "2020-06", "validation": "2020-07", "test": "2020-08"},
        "frequency_minutes": 30,
        "forecast_horizon_minutes": int(FORECAST_HORIZON.total_seconds() / 60),
        "minimum_split_gap_rule": "strictly greater than 8 hours between final and first t0",
        "embargo_applied": "purge the final 8.5 hours of June training and July validation origins",
        "sampler_valid_origin_lists": [
            str(data_root / "coverage_audit" / "raster_value_checks" / month / "sampler_valid_origins.csv")
            for month in MONTHS
        ],
        "frozen_gsp_manifest": str(frozen_gsp_manifest),
        "rss_midas_mask": str(mask_path),
        "midas_rule_status": "preliminary any-station, latest version-1 one-hour GHI no more than 60 minutes old; QC/time semantics remain under review",
        "selected_origin_csv": str(selected_path),
        "full_join_csv": str(csv_path),
        "per_gsp": summaries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    count_table = selected_rows.groupby(["gsp_id", "split"]).size().unstack(fill_value=0)
    print(count_table.to_string(), flush=True)
    print(f"Selected origins: {selected_path}", flush=True)
    print(f"Full joined table: {csv_path}", flush=True)
    print(f"Split manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
