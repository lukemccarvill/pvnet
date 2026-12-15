"""Audit UKV and PV_Live validity with OCF sampler rules on a shared grid.

Run in the PVNet/OCF environment beside the staged monthly stores. Supply the
MIDAS+RSS mask generated locally by ``audit_midas_rss_gsp_overlap.py`` to get
the four-source intersection. This opens store coordinates/metadata and uses
the same OCF contiguous-time logic as PVNetDataset; it does not read raster
values or train a model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from ocf_data_sampler.config import load_yaml_configuration
from ocf_data_sampler.load.load_dataset import get_dataset_dict
from ocf_data_sampler.select import fill_time_periods
from ocf_data_sampler.torch_datasets.utils import find_valid_time_periods
from ocf_data_sampler.utils import minutes


def args_parser() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sampler-config", type=Path, required=True)
    p.add_argument("--ukv-store", type=Path, required=True)
    p.add_argument("--pvlive-store", type=Path, required=True)
    p.add_argument("--midas-rss-mask", type=Path, required=True,
                   help="Local MIDAS/RSS origin mask CSV copied from Mac")
    p.add_argument("--start", required=True, help="UTC origin-window start, inclusive (YYYY-MM-DD)")
    p.add_argument("--end", required=True, help="UTC origin-window end, exclusive (YYYY-MM-DD)")
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def origin_set(data: object, config: object, source: str, location_id: int | None = None) -> set[pd.Timestamp]:
    if source == "nwp":
        inputs = {"nwp": {"ukv": data}}
    elif source == "sat":
        inputs = {"sat": data}
    elif source == "generation":
        if location_id is not None:
            data = data.sel(location_id=location_id)
        inputs = {"generation": data}
    else:
        raise ValueError(source)
    periods = find_valid_time_periods(inputs, config)
    t0s = fill_time_periods(periods, freq=minutes(config.input_data.generation.time_resolution_minutes))
    return set(pd.DatetimeIndex(t0s))


def main() -> None:
    args = args_parser()
    cfg_raw = yaml.safe_load(args.sampler_config.read_text())
    cfg_raw["input_data"]["nwp"]["ukv"]["zarr_path"] = str(args.ukv_store.resolve())
    # Satellite and MIDAS validity are already represented on the same t0 grid
    # by the local mask; omit the raster source to avoid staging imagery here.
    cfg_raw["input_data"]["satellite"] = None
    cfg_raw["input_data"]["generation"]["zarr_path"] = str(args.pvlive_store.resolve())
    runtime_cfg_path = args.output_dir / "runtime_sampler_config.yaml"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runtime_cfg_path.write_text(yaml.safe_dump(cfg_raw, sort_keys=False))
    config = load_yaml_configuration(str(runtime_cfg_path))
    data = get_dataset_dict(config.input_data)
    if "ukv" not in data.get("nwp", {}):
        raise ValueError("Sampler configuration did not load UKV")
    if "generation" not in data:
        raise ValueError("Sampler configuration must load generation data")

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end)
    step = pd.Timedelta(minutes=config.input_data.generation.time_resolution_minutes)
    origins = pd.date_range(start, end - step, freq=step)
    ukv_valid = origin_set(data["nwp"]["ukv"], config, "nwp")
    generation = data["generation"]
    gsp_ids = [int(v) for v in generation.location_id.values]
    rows = []
    for gid in gsp_ids:
        pvlive_valid = origin_set(generation, config, "generation", gid)
        for t0 in origins:
            rows.append({
                "t0": t0, "gsp_id": gid,
                "ukv_valid": t0 in ukv_valid,
                "pvlive_target_window_valid": t0 in pvlive_valid,
            })
    result = pd.DataFrame(rows)
    local = pd.read_csv(args.midas_rss_mask, parse_dates=["t0"])
    local["t0"] = pd.to_datetime(local.t0).dt.tz_localize(None)
    result = result.merge(local, on="t0", how="left", validate="many_to_one")
    for field in ("midas_valid_any_station", "rss_valid_7frame_context"):
        result[field] = result[field].fillna(False).astype(bool)
    result["midas_valid"] = result.midas_valid_any_station
    result["rss_valid"] = result.rss_valid_7frame_context
    result["all_four_valid"] = result[["rss_valid", "ukv_valid", "pvlive_target_window_valid", "midas_valid"]].all(axis=1)
    result.to_csv(args.output_dir / "origin_source_masks.csv", index=False)

    grouped = result.groupby("gsp_id")
    report = []
    for gid, frame in grouped:
        fields = ["rss_valid", "ukv_valid", "pvlive_target_window_valid", "midas_valid"]
        joint = "all_four_valid"
        row = {"gsp_id": int(gid), "candidate_origins": len(frame)}
        row.update({field: int(frame[field].sum()) for field in fields})
        row[joint] = int(frame[joint].sum())
        report.append(row)
    (args.output_dir / "origin_source_summary.json").write_text(json.dumps({
        "window_start_utc": str(start), "window_end_exclusive_utc": str(end),
        "frequency_minutes": int(step.total_seconds() / 60),
        "sampler_config": str(args.sampler_config),
        "ukv_store": str(args.ukv_store), "pvlive_store": str(args.pvlive_store),
        "midas_rss_mask": str(args.midas_rss_mask),
        "per_gsp": report,
        "caveat": "MIDAS rule comes from the preliminary exported mask; QC/time semantics remain under review.",
    }, indent=2) + "\n")
    print(pd.DataFrame(report).to_string(index=False))
    print(f"Detailed masks: {args.output_dir / 'origin_source_masks.csv'}")
    print(f"Summary: {args.output_dir / 'origin_source_summary.json'}")


if __name__ == "__main__":
    main()
