"""Check 8-hour June 2020 coverage and PVNet batch shapes; never trains."""

from __future__ import annotations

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
WEEK_START = pd.Timestamp("2020-06-21T00:00:00Z")
WEEK_END = pd.Timestamp("2020-06-28T00:00:00Z")
GSP_ID = 199
EXPECTED_NWP = (11, 6, 24, 24)
EXPECTED_SATELLITE = (7, 11, 24, 24)
EXPECTED_GENERATION = (21,)


def main() -> None:
    root_text = os.environ.get("PVNET_DATA_ROOT", "").strip()
    if not root_text:
        raise RuntimeError("Set PVNET_DATA_ROOT before running this checker.")
    output_dir = Path(root_text) / "scaleup_2020_june"
    paths = {
        "satellite": Path(root_text) / "public_bucket_diagnostic" / "satellite_gsp199_20200621_week_public_sampler.zarr",
        "ukv": output_dir / "ukv_gsp199_20200621_week_h120_f480_sampler.zarr",
        "generation": output_dir / "pvlive_gsp199_20200621_week_h120_f480.zarr",
    }
    missing = [f"{name}: {path}" for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing coverage-check stores:\n" + "\n".join(missing))

    with DATA_CONFIG_PATH.open() as stream:
        sampler_config = yaml.safe_load(stream)
    inputs = sampler_config["input_data"]
    inputs["satellite"]["zarr_path"] = str(paths["satellite"].resolve())
    inputs["nwp"]["ukv"]["zarr_path"] = str(paths["ukv"].resolve())
    inputs["generation"]["zarr_path"] = str(paths["generation"].resolve())
    config_path = output_dir / "sampler_2020_week_8h_coverage_runtime.yaml"
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(sampler_config, sort_keys=False))

    last_origin = WEEK_END - pd.Timedelta(minutes=30)
    requested_times = pd.date_range(
        WEEK_START.tz_convert(None), last_origin.tz_convert(None), freq="30min"
    )
    period = [(requested_times[0].isoformat(sep=" "), requested_times[-1].isoformat(sep=" "))]
    datamodule = PVNetDataModule(
        configuration=str(config_path),
        train_periods=period,
        val_periods=period,
        batch_size=2,
        num_workers=0,
        prefetch_factor=None,
        persistent_workers=False,
        seed=2727831,
    )
    datamodule.setup("fit")
    dataset = datamodule.train_dataset
    print(f"GSP {GSP_ID}; requested origins: {len(requested_times)}", flush=True)
    print(f"Origins retained by full sampler: {len(dataset)}", flush=True)
    if not len(dataset):
        raise ValueError("No sample origins survived all-input coverage checks.")

    observed = {"ukv": set(), "satellite": set(), "generation": set(), "solar": set()}
    first_samples = []
    for index in range(len(dataset)):
        sample = dataset[index]
        nwp_shape = tuple(sample["nwp"]["ukv"]["nwp"].shape)
        sat_shape = tuple(sample["satellite_actual"].shape)
        generation_shape = tuple(sample["generation"].shape)
        solar_azimuth_shape = tuple(sample["solar_azimuth"].shape)
        solar_elevation_shape = tuple(sample["solar_elevation"].shape)
        observed["ukv"].add(nwp_shape)
        observed["satellite"].add(sat_shape)
        observed["generation"].add(generation_shape)
        observed["solar"].add((solar_azimuth_shape, solar_elevation_shape))
        if index < 2:
            first_samples.append(sample)

    print(f"UKV shapes: {sorted(observed['ukv'])}", flush=True)
    print(f"Satellite shapes: {sorted(observed['satellite'])}", flush=True)
    print(f"Generation shapes: {sorted(observed['generation'])}", flush=True)
    print(f"Solar azimuth/elevation shapes: {sorted(observed['solar'])}", flush=True)
    expected_solar = ((21,), (21,))
    mismatches = []
    if observed["ukv"] != {EXPECTED_NWP}:
        mismatches.append(f"UKV expected only {EXPECTED_NWP}, got {observed['ukv']}")
    if observed["satellite"] != {EXPECTED_SATELLITE}:
        mismatches.append(f"satellite expected only {EXPECTED_SATELLITE}, got {observed['satellite']}")
    if observed["generation"] != {EXPECTED_GENERATION}:
        mismatches.append(f"generation expected only {EXPECTED_GENERATION}, got {observed['generation']}")
    if observed["solar"] != {expected_solar}:
        mismatches.append(f"solar sequences expected {expected_solar}, got {observed['solar']}")
    if len(first_samples) < 2:
        mismatches.append("fewer than two samples are available to validate a batch")
    if mismatches:
        raise ValueError("8-hour coverage/shape check failed:\n- " + "\n- ".join(mismatches))

    config = OmegaConf.create(yaml.safe_load(MODEL_CONFIG_PATH.read_text()))
    config.model.location_id_mapping = {GSP_ID: 0}
    model = instantiate(config)
    batch = collate_fn(first_samples)
    validate_batch_against_config(batch, model.model)
    print("PVNet multimodal batch validation passed; no training was run.", flush=True)


if __name__ == "__main__":
    main()
