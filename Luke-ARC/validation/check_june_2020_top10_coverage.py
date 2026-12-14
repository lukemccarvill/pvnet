"""Validate sampler coverage and representative PVNet sample shapes for the top 10 GSP month."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import ocf_blosc2
import pandas as pd
import yaml
from hydra.utils import instantiate
from omegaconf import OmegaConf
from pvnet.datamodule import PVNetDataModule, collate_fn
from pvnet.utils import validate_batch_against_config


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_CONFIG_PATH = REPO_ROOT / "Luke-ARC/configs/sampler_2020_8h_scaleup.yaml"
MODEL_CONFIG_PATH = REPO_ROOT / "Luke-ARC/configs/late_fusion_8h_scaleup.yaml"
MONTH_START = pd.Timestamp("2020-06-01T00:00:00Z")
MONTH_END = pd.Timestamp("2020-07-01T00:00:00Z")
EXPECTED_UKV = (11, 6, 24, 24)
EXPECTED_SATELLITE = (7, 11, 24, 24)
EXPECTED_GENERATION = (21,)
EXPECTED_SOLAR = (21,)


def main() -> None:
    root_text = os.environ.get("PVNET_DATA_ROOT", "").strip()
    if not root_text:
        raise RuntimeError("Set PVNET_DATA_ROOT before running this checker.")
    output_dir = Path(root_text) / "scaleup_2020_june"
    manifest_path = output_dir / "top10_gsp_latest_capacity.json"
    manifest = json.loads(manifest_path.read_text())
    selected = manifest["selected_gsps"]
    gsp_ids = [int(row["gsp_id"]) for row in selected]
    if len(gsp_ids) != 10:
        raise ValueError(f"Expected 10 GSPs in {manifest_path}; got {gsp_ids}")
    default_ukv_path = output_dir / "ukv_top10_june_2020_h120_f480_sampler.zarr"
    ukv_path_text = os.environ.get("PVNET_UKV_STORE", "").strip()
    ukv_path = Path(ukv_path_text).expanduser() if ukv_path_text else default_ukv_path
    paths = {
        "satellite": output_dir / "satellite_top10_june_2020_public_sampler.zarr",
        "ukv": ukv_path,
        "generation": output_dir / "pvlive_top10_june_2020_h120_f480.zarr",
    }
    missing = [f"{name}: {path}" for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing top-10 month stores:\n" + "\n".join(missing))

    with DATA_CONFIG_PATH.open() as stream:
        config = yaml.safe_load(stream)
    inputs = config["input_data"]
    inputs["satellite"]["zarr_path"] = str(paths["satellite"].resolve())
    inputs["nwp"]["ukv"]["zarr_path"] = str(paths["ukv"].resolve())
    inputs["generation"]["zarr_path"] = str(paths["generation"].resolve())
    using_shared_all_gsp_ukv = bool(ukv_path_text)
    runtime_config_name = (
        "sampler_top10_june_2020_runtime_shared_all_gsp_ukv.yaml"
        if using_shared_all_gsp_ukv
        else "sampler_top10_june_2020_runtime.yaml"
    )
    runtime_config = output_dir / runtime_config_name
    runtime_config.write_text(yaml.safe_dump(config, sort_keys=False))

    first_origin = MONTH_START.tz_convert(None)
    last_origin = (MONTH_END - pd.Timedelta(minutes=30)).tz_convert(None)
    period = [(first_origin.isoformat(sep=" "), last_origin.isoformat(sep=" "))]
    datamodule = PVNetDataModule(
        configuration=str(runtime_config),
        train_periods=period,
        val_periods=period,
        batch_size=10,
        num_workers=0,
        prefetch_factor=None,
        persistent_workers=False,
        seed=2727831,
    )
    datamodule.setup("fit")
    dataset = datamodule.train_dataset
    if dataset.complete_generation:
        counts = {int(gid): len(dataset.valid_t0_times) for gid in gsp_ids}
        per_location_indices = {
            int(gid): np.arange(i * len(dataset.valid_t0_times), (i + 1) * len(dataset.valid_t0_times))
            for i, gid in enumerate(gsp_ids)
        }
    else:
        valid_pairs = dataset.valid_t0_and_location_ids
        counts = valid_pairs.groupby("location_id").size().to_dict()
        per_location_indices = {
            int(gid): np.flatnonzero(valid_pairs["location_id"].to_numpy(dtype=int) == gid)
            for gid in gsp_ids
        }
    missing_locations = sorted(set(gsp_ids) - {int(key) for key in counts})
    print(f"Requested origins per GSP: 1,440; total origins retained: {len(dataset)}", flush=True)
    for row in selected:
        gid = int(row["gsp_id"])
        print(
            f"rank={int(row['rank'])} GSP={gid} ({row['gsp_name']}): "
            f"capacity={float(row['capacity_mwp']):.3f} MWp; valid origins={int(counts.get(gid, 0))}",
            flush=True,
        )
    if missing_locations:
        raise ValueError(f"Selected GSPs with no valid samples: {missing_locations}")

    sample_indices = []
    for gid in gsp_ids:
        indices = per_location_indices[gid]
        if not len(indices):
            continue
        sample_indices.extend(sorted(set([int(indices[0]), int(indices[len(indices) // 2]), int(indices[-1])])))
    observed = {"ukv": set(), "satellite": set(), "generation": set(), "solar": set()}
    representative_samples = []
    batch_sample_by_gsp = {}
    for index in sample_indices:
        sample = dataset[index]
        gid = int(sample["location_id"])
        shapes = {
            "ukv": tuple(sample["nwp"]["ukv"]["nwp"].shape),
            "satellite": tuple(sample["satellite_actual"].shape),
            "generation": tuple(sample["generation"].shape),
            "solar": (tuple(sample["solar_azimuth"].shape), tuple(sample["solar_elevation"].shape)),
        }
        observed["ukv"].add(shapes["ukv"])
        observed["satellite"].add(shapes["satellite"])
        observed["generation"].add(shapes["generation"])
        observed["solar"].add(shapes["solar"])
        print(f"Sample shape check: GSP {gid}, t0={pd.to_datetime(sample['t0'], unit='s')}, {shapes}", flush=True)
        representative_samples.append(sample)
        batch_sample_by_gsp.setdefault(gid, sample)

    expected = {
        "ukv": {EXPECTED_UKV},
        "satellite": {EXPECTED_SATELLITE},
        "generation": {EXPECTED_GENERATION},
        "solar": {(EXPECTED_SOLAR, EXPECTED_SOLAR)},
    }
    mismatches = [f"{key}: expected {expected[key]}, got {observed[key]}" for key in expected if observed[key] != expected[key]]
    if mismatches:
        raise ValueError("Representative sample shape mismatch:\n- " + "\n- ".join(mismatches))

    model_cfg = OmegaConf.create(yaml.safe_load(MODEL_CONFIG_PATH.read_text()))
    model_cfg.model.location_id_mapping = {gid: i for i, gid in enumerate(gsp_ids)}
    lightning_model = instantiate(model_cfg)
    batch = collate_fn([batch_sample_by_gsp[gid] for gid in gsp_ids])
    validate_batch_against_config(batch, lightning_model.model)
    report_path = output_dir / (
        "top10_june_2020_shared_all_gsp_ukv_sampler_coverage.json"
        if using_shared_all_gsp_ukv
        else "top10_june_2020_sampler_coverage.json"
    )
    report = {
        "selected_gsp_ids": gsp_ids,
        "ukv_store": str(paths["ukv"]),
        "requested_origins_per_gsp": 1440,
        "valid_origins_by_gsp": {str(int(gid)): int(count) for gid, count in counts.items()},
        "representative_shapes": {name: [list(shape) for shape in sorted(shapes)] for name, shapes in observed.items()},
        "batch_validation_passed": True,
        "training_run": False,
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"Top-10 multimodal batch validation passed; no training was run.", flush=True)
    print(f"Coverage report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
