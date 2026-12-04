"""Validate and train the one-week PVNet 2020 smoke test on HTC."""

from __future__ import annotations

import json
import os
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import ocf_blosc2
import pandas as pd
import torch
import xarray as xr
import yaml
from hydra.utils import instantiate
from lightning.pytorch import Callback, Trainer
from ocf_data_sampler.load.satellite import open_sat_data
from ocf_data_sampler.select import fill_time_periods, find_contiguous_t0_periods
from ocf_data_sampler.torch_datasets.utils import find_valid_time_periods
from omegaconf import OmegaConf
from pvnet.datamodule import PVNetDataModule, collate_fn
from pvnet.utils import validate_batch_against_config


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_CONFIG_PATH = REPO_ROOT / "Luke-ARC/configs/sampler_2020_smoke.yaml"
MODEL_CONFIG_PATH = REPO_ROOT / "Luke-ARC/configs/late_fusion_3h_smoke.yaml"
WEEK_START = pd.Timestamp("2020-06-21T00:00:00Z")
WEEK_END = pd.Timestamp("2020-06-28T00:00:00Z")
SAMPLE_INTERVAL = pd.Timedelta(minutes=30)
SAT_INTERVAL_START = pd.Timedelta(minutes=-30)
FORECAST_EMBARGO = pd.Timedelta(minutes=180)
GSP_ID = 199


class MetricHistory(Callback):
    def __init__(self) -> None:
        self.rows: list[dict[str, float | int]] = []

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        row: dict[str, float | int] = {"epoch": trainer.current_epoch + 1}
        for name, value in trainer.callback_metrics.items():
            if torch.is_tensor(value) and value.numel() == 1:
                row[name] = float(value.detach().cpu())
        self.rows.append(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diagnose-only",
        action="store_true",
        help="Build and inspect the sampler datasets, then exit before model training.",
    )
    args = parser.parse_args()
    if args.diagnose_only:
        print("Diagnostic-only mode: inspect individual samples; do not collate or train.", flush=True)

    data_root_text = os.environ.get("PVNET_DATA_ROOT", "").strip()
    if not data_root_text:
        raise RuntimeError("Set PVNET_DATA_ROOT to the persistent ARC data directory before submission.")
    diagnostic_dir = Path(data_root_text).expanduser() / "public_bucket_diagnostic"
    satellite_store = diagnostic_dir / "satellite_gsp199_20200621_week_public_sampler.zarr"
    default_ukv_store = diagnostic_dir / "ukv_gsp199_20200621_week_h120_f120_sampler.zarr"
    ukv_store = Path(os.environ.get("PVNET_UKV_WEEK_STORE", str(default_ukv_store))).expanduser()
    pvlive_store = diagnostic_dir / "pvlive_gsp199_20200621_week_sampler_backup_checked.zarr"
    required_stores = (satellite_store, ukv_store, pvlive_store)
    missing = [str(path) for path in required_stores if not path.exists()]
    if missing:
        raise FileNotFoundError("Required week stores are missing:\n" + "\n".join(missing))

    # Reproduce Section 5a's valid-time and chronological split from the saved
    # satellite coordinate, without relying on the NX-hosted notebook kernel.
    satellite = open_sat_data(str(satellite_store))
    try:
        available_times = pd.DatetimeIndex(pd.to_datetime(satellite.time_utc.values))
        if satellite.shape != (2009, 11, 24, 24):
            raise ValueError(f"Unexpected staged satellite shape: {satellite.shape}")
    finally:
        satellite.close()
    nominal_t0s = pd.date_range(WEEK_START.tz_localize(None), (WEEK_END - SAMPLE_INTERVAL).tz_localize(None), freq=SAMPLE_INTERVAL)
    continuity_periods = find_contiguous_t0_periods(
        available_times,
        interval_start=SAT_INTERVAL_START,
        interval_end=pd.Timedelta(0),
        time_resolution=pd.Timedelta(minutes=5),
    )
    sampler_valid_t0s = pd.DatetimeIndex(fill_time_periods(continuity_periods, freq=SAMPLE_INTERVAL))
    valid_t0s = nominal_t0s.intersection(sampler_valid_t0s)
    dropped_t0s = nominal_t0s.difference(valid_t0s)
    split_index = round(0.8 * len(valid_t0s))
    candidate_train = valid_t0s[:split_index]
    validation_t0s = valid_t0s[split_index:]
    if not len(candidate_train) or not len(validation_t0s):
        raise ValueError("Satellite coverage leaves an empty train or validation split.")
    train_t0s = candidate_train[candidate_train + FORECAST_EMBARGO < validation_t0s[0]]
    purged_t0s = candidate_train.difference(train_t0s)
    if not len(train_t0s) or train_t0s[-1] + FORECAST_EMBARGO >= validation_t0s[0]:
        raise ValueError("Training forecast horizon overlaps the validation period.")

    # The archive has 8 missing scans, but those affect only 5 half-hour t0s.
    expected_split = (259, 66, 5, 6)
    observed_split = (len(train_t0s), len(validation_t0s), len(dropped_t0s), len(purged_t0s))
    if observed_split != expected_split:
        raise ValueError(f"Coverage/split differs from audited result: got {observed_split}, expected {expected_split}.")

    with DATA_CONFIG_PATH.open() as stream:
        data_config = yaml.safe_load(stream)
    week_input = data_config["input_data"]
    week_input["nwp"] = {"ukv": week_input["nwp"]["ukv"]}
    week_input["satellite"]["zarr_path"] = str(satellite_store.resolve())
    week_input["generation"]["zarr_path"] = str(pvlive_store.resolve())
    week_input["generation"].update(
        interval_start_minutes=-120, interval_end_minutes=180, time_resolution_minutes=30
    )
    week_input["nwp"]["ukv"]["zarr_path"] = str(ukv_store.resolve())
    week_input["nwp"]["ukv"].update(
        interval_start_minutes=-120, interval_end_minutes=120, time_resolution_minutes=60
    )
    week_input["solar_position"].update(
        interval_start_minutes=-120, interval_end_minutes=180, time_resolution_minutes=30
    )
    config_path = diagnostic_dir / "pvnet_2020_week_smoke_configuration.yaml"
    config_path.write_text(yaml.safe_dump(data_config, sort_keys=False))

    train_period = [(train_t0s[0].isoformat(sep=" "), train_t0s[-1].isoformat(sep=" "))]
    val_period = [(validation_t0s[0].isoformat(sep=" "), validation_t0s[-1].isoformat(sep=" "))]
    datamodule = PVNetDataModule(
        configuration=str(config_path),
        train_periods=train_period,
        val_periods=val_period,
        batch_size=8,
        num_workers=0,
        prefetch_factor=None,
        persistent_workers=False,
        seed=2727831,
    )
    datamodule.setup("fit")
    train_count = len(datamodule.train_dataset)
    val_count = len(datamodule.val_dataset)
    actual_train_t0s = pd.DatetimeIndex(datamodule.train_dataset.valid_t0_times)
    actual_val_t0s = pd.DatetimeIndex(datamodule.val_dataset.dataset.valid_t0_times)
    missing_train_t0s = train_t0s.difference(actual_train_t0s)
    missing_val_t0s = validation_t0s.difference(actual_val_t0s)
    source_missing_t0s = {}
    requested_t0s = train_t0s.append(validation_t0s)
    for source in ("sat", "nwp", "generation"):
        source_periods = find_valid_time_periods(
            {source: datamodule.train_dataset.datasets_dict[source]},
            datamodule.train_dataset.config,
        )
        source_t0s = pd.DatetimeIndex(fill_time_periods(source_periods, freq=SAMPLE_INTERVAL))
        source_missing_t0s[source] = requested_t0s.difference(source_t0s)
    print(f"Satellite archive scans: {len(available_times)}; required scans: 2017; gaps preserved: 8", flush=True)
    print(f"Dropped incomplete satellite sample starts: {len(dropped_t0s)}", flush=True)
    print(f"Purged training starts for 180-minute forecast embargo: {len(purged_t0s)}", flush=True)
    print(
        f"Satellite-only planned starts: {len(train_t0s)} train; {len(validation_t0s)} validation",
        flush=True,
    )
    print(f"PVNetDataset counts after all-input coverage checks: {train_count} train; {val_count} validation", flush=True)
    for source, unavailable in source_missing_t0s.items():
        print(f"Starts individually unavailable from {source}: {len(unavailable)}", flush=True)
        if len(unavailable):
            print(f"  {source} unavailable t0s:", unavailable.tolist(), flush=True)
    print(f"Additional train starts unavailable in the full sampler: {len(missing_train_t0s)}", flush=True)
    if len(missing_train_t0s):
        print("Additional missing train t0s:", missing_train_t0s.tolist(), flush=True)
    print(f"Additional validation starts unavailable in the full sampler: {len(missing_val_t0s)}", flush=True)
    if len(missing_val_t0s):
        print("Additional missing validation t0s:", missing_val_t0s.tolist(), flush=True)
    print(f"Train t0 range: {train_t0s[0]} to {train_t0s[-1]}", flush=True)
    print(f"Validation t0 range: {validation_t0s[0]} to {validation_t0s[-1]}", flush=True)
    print(f"Last train target: {train_t0s[-1] + FORECAST_EMBARGO}; first validation t0: {validation_t0s[0]}", flush=True)
    if not actual_train_t0s.isin(train_t0s).all() or not actual_val_t0s.isin(validation_t0s).all():
        raise ValueError("The full sampler returned t0s outside their planned chronological split.")
    if not len(actual_train_t0s) or not len(actual_val_t0s):
        raise ValueError("The full sampler has an empty train or validation split.")
    if actual_train_t0s[-1] + FORECAST_EMBARGO >= actual_val_t0s[0]:
        raise ValueError("The full sampler's last train forecast overlaps its first validation origin.")
    if train_count != len(actual_train_t0s) or val_count != len(actual_val_t0s):
        raise ValueError(
            f"Dataset length disagrees with its valid_t0_times: lengths={(train_count, val_count)}, "
            f"timestamp counts={(len(actual_train_t0s), len(actual_val_t0s))}."
        )

    with MODEL_CONFIG_PATH.open() as stream:
        model_config = OmegaConf.create(yaml.safe_load(stream))
    ukv_model_cfg = model_config.model
    expected_nwp_length = (
        int(ukv_model_cfg.nwp_history_minutes.ukv)
        + int(ukv_model_cfg.nwp_forecast_minutes.ukv)
    ) // int(ukv_model_cfg.nwp_interval_minutes.ukv) + 1

    if args.diagnose_only:
        mismatches = []
        for split_name, dataset in (("train", datamodule.train_dataset), ("validation", datamodule.val_dataset)):
            lengths = Counter()
            for index in range(len(dataset)):
                sample = dataset[index]
                sample_t0 = pd.to_datetime(sample["t0"], unit="s")
                sequence_length = int(sample["nwp"]["ukv"]["nwp"].shape[0])
                lengths[sequence_length] += 1
                if sequence_length != expected_nwp_length:
                    mismatches.append((split_name, index, sample_t0, sequence_length))
            print(f"{split_name} UKV sequence-length counts: {dict(sorted(lengths.items()))}", flush=True)
        print(f"Expected UKV sequence length: {expected_nwp_length}", flush=True)
        print(f"Samples with an unexpected UKV sequence length: {len(mismatches)}", flush=True)

        if mismatches:
            nwp_cfg = data_config["input_data"]["nwp"]["ukv"]
            interval_minutes = int(nwp_cfg["time_resolution_minutes"])
            interval_start = pd.Timedelta(minutes=int(nwp_cfg["interval_start_minutes"]))
            interval_end = pd.Timedelta(minutes=int(nwp_cfg["interval_end_minutes"]))
            dropout_minutes = min(map(int, nwp_cfg["dropout_timedeltas_minutes"]))
            print("Unexpected UKV samples (split, index, t0, length):", flush=True)
            for row in mismatches:
                print(f"  {row}", flush=True)

            with xr.open_zarr(ukv_store, consolidated=True, chunks=None) as ukv_ds:
                init_times = pd.DatetimeIndex(ukv_ds["init_time"].values).tz_localize("UTC")
                for split_name, index, sample_t0, _ in mismatches:
                    t0_utc = sample_t0.tz_localize("UTC") if sample_t0.tzinfo is None else sample_t0.tz_convert("UTC")
                    target_times = pd.date_range(
                        (sample_t0 + interval_start).ceil(f"{interval_minutes}min"),
                        (sample_t0 + interval_end).ceil(f"{interval_minutes}min"),
                        freq=f"{interval_minutes}min",
                    )
                    available_at = t0_utc + pd.Timedelta(minutes=dropout_minutes)
                    eligible_inits = init_times[init_times <= available_at]
                    print(f"  {split_name}[{index}] NWP detail:", flush=True)
                    if not len(eligible_inits):
                        print(f"    no UKV init available by {available_at}", flush=True)
                        continue
                    selected_init = eligible_inits[-1]
                    required_steps = target_times.tz_localize("UTC") - selected_init
                    selected_cycle = ukv_ds["UKV"].sel(
                        init_time=selected_init.tz_localize(None).to_datetime64(), variable="t"
                    ).isel(x=12, y=12)
                    finite_steps = pd.to_timedelta(
                        ukv_ds["step"].values[np.isfinite(selected_cycle.values)]
                    )
                    print(
                        f"    selected init={selected_init}; required steps={list(required_steps)}; "
                        f"finite steps at crop centre={list(finite_steps)}",
                        flush=True,
                    )
        print("Diagnostic-only run complete; training was not started.", flush=True)
        return

    model_config.model.location_id_mapping = {GSP_ID: 0}
    lightning_model = instantiate(model_config)
    batch = next(iter(datamodule.train_dataloader()))
    validate_batch_against_config(batch, lightning_model.model)
    print("Satellite batch:", tuple(batch["satellite_actual"].shape), flush=True)
    print("UKV batch:", tuple(batch["nwp"]["ukv"]["nwp"].shape), flush=True)
    print("Generation batch:", tuple(batch["generation"].shape), flush=True)
    print("Multimodal training batch validation passed.", flush=True)

    # PVNet's validation-start hook collates two groups of up to 16 samples for
    # forecast plots, even when logging is disabled. Preflight those exact
    # groups so any irregular source shape is reported with its sample t0.
    for plot_group in range(2):
        start = plot_group * 16
        stop = min(start + 16, len(datamodule.val_dataset))
        samples = [datamodule.val_dataset[index] for index in range(start, stop)]
        print(f"Validation plot group {plot_group + 1} sample shapes:", flush=True)
        for offset, sample in enumerate(samples, start=start):
            t0 = pd.to_datetime(sample["t0"], unit="s")
            nwp_shape = tuple(sample["nwp"]["ukv"]["nwp"].shape)
            sat_shape = tuple(sample["satellite_actual"].shape)
            generation_shape = tuple(sample["generation"].shape)
            print(
                f"  index={offset}, t0={t0}, UKV={nwp_shape}, "
                f"satellite={sat_shape}, generation={generation_shape}",
                flush=True,
            )
        try:
            collate_fn(samples)
        except ValueError as exc:
            raise ValueError(
                f"Validation plot group {plot_group + 1} cannot be collated; see per-sample shapes above."
            ) from exc
    print("Validation plot groups collate; starting the three-epoch CPU smoke test.", flush=True)

    if args.diagnose_only:
        print("Diagnostic-only run complete; training was not started.", flush=True)
        return

    torch.set_num_threads(min(2, os.cpu_count() or 1))
    metric_history = MetricHistory()
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=3,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=True,
        callbacks=[metric_history],
        enable_model_summary=False,
        log_every_n_steps=10,
        default_root_dir=str(diagnostic_dir / "training_run"),
    )
    trainer.fit(
        lightning_model,
        train_dataloaders=datamodule.train_dataloader(),
        val_dataloaders=datamodule.val_dataloader(),
    )
    metrics = {
        "accelerator": "cpu",
        "epochs_completed": trainer.current_epoch,
        "optimizer_steps": trainer.global_step,
        "train_samples": train_count,
        "validation_samples": val_count,
        "additional_train_t0s_unavailable": len(missing_train_t0s),
        "additional_validation_t0s_unavailable": len(missing_val_t0s),
        "additional_train_t0s_unavailable_times": [str(t) for t in missing_train_t0s],
        "additional_validation_t0s_unavailable_times": [str(t) for t in missing_val_t0s],
        "starts_individually_unavailable_by_source": {
            source: [str(t) for t in times]
            for source, times in source_missing_t0s.items()
        },
        "satellite_missing_scans": 8,
        "purged_train_origins": len(purged_t0s),
        "epoch_metrics": metric_history.rows,
        "final_metrics": {
            name: float(value.detach().cpu()) if torch.is_tensor(value) else float(value)
            for name, value in trainer.callback_metrics.items()
            if np.isscalar(value) or (torch.is_tensor(value) and value.numel() == 1)
        },
    }
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    results_path = diagnostic_dir / f"pvnet_2020_week_smoke_metrics_{run_id}.json"
    results_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    print(f"Training complete: {trainer.current_epoch} epochs, {trainer.global_step} optimizer steps", flush=True)
    print(f"Metrics JSON: {results_path}", flush=True)
    print(json.dumps(metrics, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
