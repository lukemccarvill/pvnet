"""Check real top-10 PVNet samples and raster finiteness for 2020-06..08.

For each month, this uses PVNetDataModule/OCF's sampler to enumerate accepted
origins, samples spread through the month and near known archive gaps, checks
sample shapes and finite-value fractions, and validates a collated model batch.
It does not train or alter any source stores.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import ocf_blosc2  # noqa: F401; register the public archive codec
import pandas as pd
import torch
import yaml
from omegaconf import OmegaConf

from pvnet.datamodule import PVNetDataModule, collate_fn
from pvnet.utils import validate_batch_against_config


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_CONFIG_PATH = REPO_ROOT / "Luke-ARC/configs/sampler_2020_8h_scaleup.yaml"
MODEL_CONFIG_PATH = REPO_ROOT / "Luke-ARC/configs/late_fusion_8h_scaleup.yaml"
MANIFEST_RELATIVE = Path("scaleup_2020_june/top10_gsp_latest_capacity.json")
EXPECTED_UKV = (11, 6, 24, 24)
EXPECTED_SATELLITE = (7, 11, 24, 24)
EXPECTED_GENERATION = (21,)
EXPECTED_SOLAR = (21,)

FOCUS_TIMES_UTC = {
    "2020-07": [
        "2020-07-22T06:30:00Z",
        "2020-07-23T06:30:00Z",
        "2020-07-24T06:30:00Z",
        "2020-07-29T09:30:00Z",
        "2020-07-30T14:30:00Z",
    ],
    "2020-08": ["2020-08-03T10:00:00Z"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--months", nargs="+", default=["2020-06", "2020-07", "2020-08"],
        choices=["2020-06", "2020-07", "2020-08"],
        help="Months to audit; defaults to the complete June-August pilot.",
    )
    parser.add_argument("--data-root", type=Path, help="Defaults to PVNET_DATA_ROOT.")
    parser.add_argument(
        "--focus-time", action="append", default=[],
        help="Additional UTC t0 to sample (repeatable; nearest sampler-valid t0 is used).",
    )
    parser.add_argument("--samples-per-gsp", type=int, default=5)
    return parser.parse_args()


def month_store_paths(data_root: Path, month: str) -> dict[str, Path]:
    """Return the known staged monthly inputs for the 2020 plumbing pilot."""
    year_month = month.replace("-", "_")
    if month == "2020-06":
        june_dir = data_root / "scaleup_2020_june"
        satellite = june_dir / "satellite_top10_june_2020_public_sampler.zarr"
        generation = june_dir / "pvlive_top10_june_2020_h120_f480.zarr"
    else:
        satellite_dir = data_root / "scaleup_2020_satellite" / year_month
        pvlive_dir = data_root / "scaleup_2020_pvlive" / year_month
        satellite = satellite_dir / f"satellite_top10_{year_month}_public_sampler.zarr"
        generation = pvlive_dir / f"pvlive_top10_{year_month}_h120_f480.zarr"

    month_start = pd.Timestamp(f"{month}-01", tz="UTC")
    month_end = month_start + pd.offsets.MonthBegin(1)
    ukv_period = (
        f"{month_start:%Y%m%dT%H%MZ}_{month_end:%Y%m%dT%H%MZ}"
    )
    ukv = (
        data_root / "scaleup_2020_2021_ukv_all_gsps" / ukv_period
        / "ukv_all_gsps_32px_h120_f480_sampler.zarr"
    )
    return {"satellite": satellite, "ukv": ukv, "generation": generation}


def as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def utc_naive(value: Any) -> pd.Timestamp:
    if isinstance(value, (int, np.integer, float, np.floating)):
        return pd.Timestamp(pd.to_datetime(value, unit="s", utc=True).tz_localize(None))
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp


def normalize_index(values: Any) -> pd.DatetimeIndex:
    result = pd.DatetimeIndex(pd.to_datetime(values))
    if result.tz is not None:
        result = result.tz_convert("UTC").tz_localize(None)
    return result


def parse_utc_naive(value: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.tz_localize(None)


def make_sample_plan(
    dataset: Any,
    gsp_ids: list[int],
    samples_per_gsp: int,
    focus_times: list[pd.Timestamp],
) -> tuple[
    dict[int, list[tuple[int, list[str]]]],
    dict[int, int],
    dict[int, pd.DatetimeIndex],
]:
    """Choose evenly spaced valid samples plus nearest valid origins to focus times."""
    if samples_per_gsp < 1:
        raise ValueError("--samples-per-gsp must be at least 1")

    plans: dict[int, list[tuple[int, list[str]]]] = {}
    counts: dict[int, int] = {}
    valid_times_by_gsp: dict[int, pd.DatetimeIndex] = {}
    if dataset.complete_generation:
        valid_times = normalize_index(dataset.valid_t0_times)
        available_gsps = [int(location.id) for location in dataset.locations]
        missing = sorted(set(gsp_ids) - set(available_gsps))
        if missing:
            raise ValueError(f"GSPs absent from sampler locations: {missing}")
        per_location_indices = {
            gid: np.arange(i * len(valid_times), (i + 1) * len(valid_times))
            for i, gid in enumerate(available_gsps)
        }
        times_by_gsp = {gid: valid_times for gid in available_gsps}
    else:
        valid_pairs = dataset.valid_t0_and_location_ids
        per_location_indices = {}
        times_by_gsp = {}
        for gid, group in valid_pairs.groupby("location_id", sort=False):
            gid = int(gid)
            indices = group.index.to_numpy(dtype=int)
            per_location_indices[gid] = indices
            times_by_gsp[gid] = normalize_index(group["t0"].to_numpy())

    for gid in gsp_ids:
        if gid not in per_location_indices or not len(per_location_indices[gid]):
            raise ValueError(f"GSP {gid} has no valid sampler origins in this month")
        indices = per_location_indices[gid]
        times = times_by_gsp[gid]
        if len(indices) != len(times):
            raise ValueError(f"Index/time count mismatch for GSP {gid}: {len(indices)} vs {len(times)}")
        counts[gid] = len(indices)
        valid_times_by_gsp[gid] = times

        slots: dict[int, list[str]] = {}
        quantiles = np.linspace(0, len(indices) - 1, num=min(samples_per_gsp, len(indices)), dtype=int)
        for position, sample_position in enumerate(np.unique(quantiles)):
            index = int(indices[sample_position])
            slots.setdefault(index, []).append(f"spread_{position + 1}")
        for focus in focus_times:
            distances = np.abs(times.asi8 - focus.value)
            position = int(np.argmin(distances))
            index = int(indices[position])
            delta_minutes = int(round(distances[position] / pd.Timedelta(minutes=1).value))
            slots.setdefault(index, []).append(f"near_{focus.isoformat()}_delta_{delta_minutes}m")
        plans[gid] = [(index, labels) for index, labels in slots.items()]
    return plans, counts, valid_times_by_gsp


def summarize_array(
    value: Any,
    channel_names: list[str] | None = None,
) -> dict[str, Any]:
    array = as_numpy(value)
    finite = np.isfinite(array)
    finite_values = array[finite]
    summary: dict[str, Any] = {
        "shape": list(array.shape),
        "finite_fraction": float(finite.mean()) if array.size else 0.0,
        "finite_min": float(finite_values.min()) if finite_values.size else None,
        "finite_max": float(finite_values.max()) if finite_values.size else None,
    }
    if array.ndim == 4:
        by_channel = finite.mean(axis=(0, 2, 3))
        names = channel_names or [str(i) for i in range(array.shape[1])]
        summary["finite_fraction_by_channel"] = {
            name: float(by_channel[i]) for i, name in enumerate(names)
        }
    return summary


def inspect_month(
    month: str,
    data_root: Path,
    gsp_ids: list[int],
    args: argparse.Namespace,
) -> dict[str, Any]:
    paths = month_store_paths(data_root, month)
    missing = [f"{name}: {path}" for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing {month} input stores:\n" + "\n".join(missing))

    month_start = pd.Timestamp(f"{month}-01", tz="UTC")
    month_end = month_start + pd.offsets.MonthBegin(1)
    output_dir = data_root / "coverage_audit" / "raster_value_checks" / month.replace("-", "_")
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_config = yaml.safe_load(DATA_CONFIG_PATH.read_text())
    raw_config["input_data"]["satellite"]["zarr_path"] = str(paths["satellite"].resolve())
    raw_config["input_data"]["nwp"]["ukv"]["zarr_path"] = str(paths["ukv"].resolve())
    raw_config["input_data"]["generation"]["zarr_path"] = str(paths["generation"].resolve())
    runtime_config = output_dir / "runtime_sampler_config.yaml"
    runtime_config.write_text(yaml.safe_dump(raw_config, sort_keys=False))

    first_origin = month_start.tz_localize(None)
    last_origin = (month_end - pd.Timedelta(minutes=30)).tz_localize(None)
    period = [(first_origin.isoformat(sep=" "), last_origin.isoformat(sep=" "))]
    datamodule = PVNetDataModule(
        configuration=str(runtime_config), train_periods=period, val_periods=period,
        batch_size=len(gsp_ids), num_workers=0, prefetch_factor=None,
        persistent_workers=False, seed=2727831,
    )
    datamodule.setup("fit")
    dataset = datamodule.train_dataset
    if not len(dataset):
        raise ValueError(f"No complete sampler-valid samples found for {month}")

    focus_times = [parse_utc_naive(value) for value in FOCUS_TIMES_UTC.get(month, [])]
    focus_times.extend(parse_utc_naive(value) for value in args.focus_time)
    sample_plan, counts, valid_times_by_gsp = make_sample_plan(
        dataset, gsp_ids, args.samples_per_gsp, focus_times
    )

    with DATA_CONFIG_PATH.open() as stream:
        config = yaml.safe_load(stream)
    satellite_channels = list(config["input_data"]["satellite"]["channels"])
    ukv_channels = list(config["input_data"]["nwp"]["ukv"]["channels"])
    sample_rows = []
    samples_for_batch = {}
    per_gsp_samples = {}
    for gid in gsp_ids:
        per_gsp_samples[gid] = []
        for index, labels in sample_plan[gid]:
            sample = dataset[index]
            sample_gid = int(sample["location_id"])
            if sample_gid != gid:
                raise ValueError(f"Dataset index {index} mapped to GSP {sample_gid}, expected {gid}")
            t0 = utc_naive(sample["t0"])
            nwp = sample["nwp"]["ukv"]["nwp"]
            satellite = sample["satellite_actual"]
            generation = sample["generation"]
            solar_azimuth = sample["solar_azimuth"]
            solar_elevation = sample["solar_elevation"]
            summaries = {
                "ukv": summarize_array(nwp, ukv_channels),
                "satellite": summarize_array(satellite, satellite_channels),
                "generation": summarize_array(generation),
                "solar_azimuth": summarize_array(solar_azimuth),
                "solar_elevation": summarize_array(solar_elevation),
            }
            expected_shapes = {
                "ukv": EXPECTED_UKV,
                "satellite": EXPECTED_SATELLITE,
                "generation": EXPECTED_GENERATION,
                "solar_azimuth": EXPECTED_SOLAR,
                "solar_elevation": EXPECTED_SOLAR,
            }
            values = {
                "ukv": nwp,
                "satellite": satellite,
                "generation": generation,
                "solar_azimuth": solar_azimuth,
                "solar_elevation": solar_elevation,
            }
            for name, value in values.items():
                if tuple(as_numpy(value).shape) != expected_shapes[name]:
                    raise ValueError(
                        f"{month} GSP {gid} {name} shape {tuple(as_numpy(value).shape)}; "
                        f"expected {expected_shapes[name]}"
                    )
                if summaries[name]["finite_fraction"] == 0:
                    raise ValueError(f"{month} GSP {gid} t0={t0} has no finite {name} values")
                sample_rows.append({
                    "month": month, "gsp_id": gid, "t0_utc": t0.isoformat(),
                    "sample_reason": ";".join(labels), "input": name,
                    **summaries[name],
                })
            per_gsp_samples[gid].append(sample)
            samples_for_batch.setdefault(gid, sample)

    model_cfg = OmegaConf.create(yaml.safe_load(MODEL_CONFIG_PATH.read_text()))
    model_cfg.model.location_id_mapping = {gid: i for i, gid in enumerate(gsp_ids)}
    model = hydra.utils.instantiate(model_cfg)
    batch = collate_fn([samples_for_batch[gid] for gid in gsp_ids])
    validate_batch_against_config(batch, model.model)

    summary = {
        "month": month,
        "candidate_sampler_samples": int(len(dataset)),
        "valid_samples_by_gsp": {str(gid): int(counts[gid]) for gid in gsp_ids},
        "sampled_examples_by_gsp": {
            str(gid): len(per_gsp_samples[gid]) for gid in gsp_ids
        },
        "gsp_ids": gsp_ids,
        "input_stores": {name: str(path) for name, path in paths.items()},
        "raster_value_rows": sample_rows,
        "model_batch_shape_validation_passed": True,
        "training_run": False,
        "focus_times_utc": [value.isoformat() for value in focus_times],
    }
    (output_dir / "raster_value_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    pd.DataFrame(sample_rows).to_csv(output_dir / "sample_value_details.csv", index=False)
    origin_rows = [
        {"month": month, "gsp_id": gid, "t0_utc": t0.isoformat()}
        for gid, times in valid_times_by_gsp.items()
        for t0 in times
    ]
    origins_path = output_dir / "sampler_valid_origins.csv"
    pd.DataFrame(origin_rows).to_csv(origins_path, index=False)
    print(f"\n{month}: {len(dataset)} sampler-valid GSP/origin samples", flush=True)
    for gid in gsp_ids:
        print(
            f"GSP {gid}: {counts[gid]} valid origins; "
            f"{len(per_gsp_samples[gid])} raster samples inspected", flush=True
        )
    compact = pd.DataFrame(sample_rows)
    print(
        compact.groupby("input")["finite_fraction"].agg(["min", "median", "max"]).to_string(),
        flush=True,
    )
    print(f"Raster value details: {output_dir / 'sample_value_details.csv'}", flush=True)
    print(f"Sampler-valid origins: {origins_path}", flush=True)
    print(f"Summary: {output_dir / 'raster_value_summary.json'}", flush=True)
    return summary


def main() -> None:
    args = parse_args()
    root_text = str(args.data_root) if args.data_root else os.environ.get("PVNET_DATA_ROOT", "").strip()
    if not root_text:
        raise RuntimeError("Set PVNET_DATA_ROOT or pass --data-root")
    data_root = Path(root_text).expanduser().resolve()
    manifest_path = data_root / MANIFEST_RELATIVE
    manifest = json.loads(manifest_path.read_text())
    gsp_ids = [int(row["gsp_id"]) for row in manifest["selected_gsps"]]
    if len(gsp_ids) != 10:
        raise ValueError(f"Expected 10 frozen GSPs in {manifest_path}; found {gsp_ids}")
    for month in args.months:
        inspect_month(month, data_root, gsp_ids, args)


if __name__ == "__main__":
    main()
