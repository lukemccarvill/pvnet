"""Train a June 2020 top-10 PVNet pilot and evaluate its untouched holdout."""

from __future__ import annotations

import json
import os
import shutil
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import ocf_blosc2  # noqa: F401  (registers the public archive's Zarr codec)
import torch
import yaml
from hydra.utils import instantiate
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, ModelSummary
from ocf_data_sampler.torch_datasets.pvnet_dataset import PVNetDataset
from ocf_data_sampler.torch_datasets.utils.torch_batch_utils import copy_batch_to_device
from omegaconf import OmegaConf

from pvnet.datamodule import PVNetDataModule, collate_fn
from pvnet.utils import validate_batch_against_config


REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIG_PATH = REPO_ROOT / "Luke-ARC/configs/late_fusion_8h_scaleup.yaml"
DATA_CONFIG_PATH = REPO_ROOT / "Luke-ARC/configs/sampler_2020_8h_scaleup.yaml"
SEED = 2727831
BATCH_SIZE = 16
MAX_EPOCHS = 12
EARLY_STOPPING_PATIENCE = 7
NUM_WORKERS = int(os.environ.get("PVNET_NUM_WORKERS", "0"))

# Provisional plumbing-pilot split. Every boundary has an 8.5-hour gap between
# the final origin in one partition and the first origin in the next. With
# 30-minute origins this prevents any training/validation target window from
# reaching into the following partition.
SPLITS = {
    "train": ("2020-06-01 00:00:00", "2020-06-20 15:30:00"),
    "validation": ("2020-06-21 00:00:00", "2020-06-25 15:30:00"),
    # PV_Live was fetched through 2020-07-01 00:00 UTC, so the final usable
    # origin is 2020-06-30 15:30 (its +8-hour target ends at 23:30).
    "test": ("2020-06-26 00:00:00", "2020-06-30 15:30:00"),
}


def period(start: str, end: str) -> list[tuple[str, str]]:
    """Return sampler period strings, which are interpreted as UTC-naive."""
    return [(start, end)]


def validate_split_embargo() -> None:
    """Require each chronological partition boundary to purge the full horizon."""
    ordered = list(SPLITS.items())
    for (left_name, (_, left_end)), (right_name, (right_start, _)) in zip(ordered, ordered[1:]):
        gap = datetime.fromisoformat(right_start) - datetime.fromisoformat(left_end)
        if gap <= timedelta(minutes=480):
            raise ValueError(
                f"Split boundary {left_name}->{right_name} has only {gap}; "
                "it must exceed the 480-minute forecast horizon."
            )


def paths_from_environment() -> tuple[Path, Path, Path, Path, Path]:
    """Resolve the data root, month directory, and required input stores."""
    root = os.environ.get("PVNET_DATA_ROOT", "").strip()
    if not root:
        raise RuntimeError("Set PVNET_DATA_ROOT before submitting this job.")
    data_dir = Path(root).expanduser() / "scaleup_2020_june"
    stores = (
        data_dir / "satellite_top10_june_2020_public_sampler.zarr",
        data_dir / "ukv_top10_june_2020_h120_f480_sampler.zarr",
        data_dir / "pvlive_top10_june_2020_h120_f480.zarr",
    )
    manifest = data_dir / "top10_gsp_latest_capacity.json"
    missing = [str(path) for path in (*stores, manifest) if not path.exists()]
    if missing:
        raise FileNotFoundError("Required June top-10 inputs are missing:\n" + "\n".join(missing))
    return data_dir, *stores, manifest


def make_runtime_configs(
    satellite_path: Path,
    ukv_path: Path,
    generation_path: Path,
    gsp_ids: list[int],
    run_dir: Path,
) -> tuple[Path, Any]:
    """Write isolated configs with real store paths and the frozen GSP mapping."""
    sampler = yaml.safe_load(DATA_CONFIG_PATH.read_text())
    sampler["input_data"]["satellite"]["zarr_path"] = str(satellite_path.resolve())
    sampler["input_data"]["nwp"]["ukv"]["zarr_path"] = str(ukv_path.resolve())
    sampler["input_data"]["generation"]["zarr_path"] = str(generation_path.resolve())
    sampler_path = run_dir / "sampler_config.yaml"
    sampler_path.write_text(yaml.safe_dump(sampler, sort_keys=False))

    model_config = OmegaConf.create(yaml.safe_load(MODEL_CONFIG_PATH.read_text()))
    model_config.model.location_id_mapping = {gid: index for index, gid in enumerate(gsp_ids)}
    OmegaConf.save(model_config, run_dir / "model_config.yaml")
    shutil.copy2(DATA_CONFIG_PATH, run_dir / "sampler_config_template.yaml")
    return sampler_path, model_config


def test_metrics(model: Any, test_dataset: PVNetDataset, device: torch.device) -> dict[str, Any]:
    """Evaluate holdout samples in shape-compatible batches and aggregate metrics."""
    model.eval()
    forecast_len = int(model.model.forecast_len)
    quantiles = [float(q) for q in model.model.output_quantiles]
    median_index = min(range(len(quantiles)), key=lambda i: abs(quantiles[i] - 0.5))
    accumulators: dict[str, dict[str, Any]] = {}
    pending: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    counts_by_gsp: dict[str, int] = defaultdict(int)

    def new_accumulator() -> dict[str, Any]:
        return {
            "n": 0,
            "mae": np.zeros(forecast_len),
            "mse": np.zeros(forecast_len),
            "persistence_mae": np.zeros(forecast_len),
            "persistence_mse": np.zeros(forecast_len),
            "pinball": np.zeros(forecast_len),
            "below": np.zeros((forecast_len, len(quantiles))),
            "daylight_n": np.zeros(forecast_len),
        }

    def evaluate(samples: list[dict[str, Any]]) -> None:
        batch = copy_batch_to_device(collate_fn(samples), device)
        with torch.inference_mode():
            prediction = model.model(batch)
            target = batch["generation"][:, -forecast_len:]
            median = prediction[..., median_index]
            history = batch["generation"][:, :-forecast_len]
            valid_history = (history >= 0) & torch.isfinite(history)
            if not valid_history.any(dim=1).all():
                raise ValueError("A test sample has no valid generation history for persistence.")
            reversed_index = valid_history.flip(dims=[1]).float().argmax(dim=1)
            last_index = history.shape[1] - 1 - reversed_index
            row_index = torch.arange(history.shape[0], device=history.device)
            persistence = history[row_index, last_index].unsqueeze(1).expand_as(target)

            error = target.unsqueeze(-1) - prediction
            q = torch.as_tensor(quantiles, device=target.device, dtype=target.dtype).view(1, 1, -1)
            pinball = 2 * torch.maximum((q - 1) * error, q * error).mean(dim=2)
            daylight = target >= 0.01
            ids = batch["location_id"].detach().cpu().numpy().astype(int)

            for row, gid in enumerate(ids):
                key = str(int(gid))
                stats = accumulators.setdefault(key, new_accumulator())
                y = target[row]
                med = median[row]
                pers = persistence[row]
                stats["n"] += 1
                stats["mae"] += (med - y).abs().cpu().numpy()
                stats["mse"] += ((med - y) ** 2).cpu().numpy()
                stats["persistence_mae"] += (pers - y).abs().cpu().numpy()
                stats["persistence_mse"] += ((pers - y) ** 2).cpu().numpy()
                stats["pinball"] += pinball[row].cpu().numpy()
                mask = daylight[row]
                stats["daylight_n"] += mask.cpu().numpy().astype(float)
                stats["below"] += (
                    (y[:, None] <= prediction[row]).cpu().numpy()
                    * mask[:, None].cpu().numpy()
                )
                counts_by_gsp[key] += 1

    def shape_key(sample: dict[str, Any]) -> tuple[Any, ...]:
        return (
            tuple(sample["nwp"]["ukv"]["nwp"].shape),
            tuple(sample["satellite_actual"].shape),
            tuple(sample["generation"].shape),
        )

    batch_size = BATCH_SIZE
    print(f"Evaluating held-out test set: {len(test_dataset)} samples", flush=True)
    for index in range(len(test_dataset)):
        sample = test_dataset[index]
        bucket = pending[shape_key(sample)]
        bucket.append(sample)
        if len(bucket) >= batch_size:
            evaluate(bucket)
            bucket.clear()
        if (index + 1) % 500 == 0:
            print(f"Test samples read: {index + 1}/{len(test_dataset)}", flush=True)
    for bucket in pending.values():
        if bucket:
            evaluate(bucket)

    def summarize(stats: dict[str, Any]) -> dict[str, Any]:
        n = stats["n"]
        daylight_n = np.maximum(stats["daylight_n"], 1)
        mae = stats["mae"] / n
        mse = stats["mse"] / n
        persistence_mae = stats["persistence_mae"] / n
        persistence_mse = stats["persistence_mse"] / n
        return {
            "samples": n,
            "overall_mae": float(mae.mean()),
            "overall_mse": float(mse.mean()),
            "overall_persistence_mae": float(persistence_mae.mean()),
            "overall_persistence_mse": float(persistence_mse.mean()),
            "overall_pinball_loss": float((stats["pinball"] / n).mean()),
            "lead_minutes": [30 * (i + 1) for i in range(forecast_len)],
            "mae_by_lead": mae.tolist(),
            "mse_by_lead": mse.tolist(),
            "persistence_mae_by_lead": persistence_mae.tolist(),
            "persistence_mse_by_lead": persistence_mse.tolist(),
            "pinball_loss_by_lead": (stats["pinball"] / n).tolist(),
            "quantile_fraction_below_daylight": {
                str(q): (stats["below"][:, qi] / daylight_n).tolist()
                for qi, q in enumerate(quantiles)
            },
        }

    return {
        "quantiles": quantiles,
        "pooled": summarize(
            {
                field: sum((value[field] for value in accumulators.values()), new_accumulator()[field])
                if field != "n"
                else sum(value["n"] for value in accumulators.values())
                for field in new_accumulator()
            }
        ),
        "by_gsp": {
            gid: summarize(stats)
            for gid, stats in sorted(accumulators.items(), key=lambda x: int(x[0]))
        },
        "sample_counts_by_gsp": dict(sorted(counts_by_gsp.items(), key=lambda x: int(x[0]))),
    }


def main() -> None:
    validate_split_embargo()
    data_dir, satellite_path, ukv_path, generation_path, manifest_path = paths_from_environment()
    manifest = json.loads(manifest_path.read_text())
    selected = manifest["selected_gsps"]
    gsp_ids = [int(row["gsp_id"]) for row in selected]
    if len(gsp_ids) != 10 or len(set(gsp_ids)) != 10:
        raise ValueError(f"Expected ten unique GSPs in frozen manifest; got {gsp_ids}")

    run_id = datetime.now(timezone.utc).strftime("june_2020_top10_8h_%Y%m%dT%H%M%SZ")
    run_dir = data_dir / "model_runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    sampler_path, model_config = make_runtime_configs(
        satellite_path, ukv_path, generation_path, gsp_ids, run_dir
    )
    shutil.copy2(manifest_path, run_dir / "top10_gsp_manifest.json")
    seed_everything(SEED, workers=True)

    train_start, train_end = SPLITS["train"]
    val_start, val_end = SPLITS["validation"]
    test_start, test_end = SPLITS["test"]
    split_manifest = {
        "status": "provisional June 2020 plumbing pilot; not a final skill evaluation",
        "timezone": "UTC",
        "forecast_minutes": 480,
        "purge_minutes": 480,
        "splits": {name: {"start": start, "end": end} for name, (start, end) in SPLITS.items()},
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "gsp_ids": gsp_ids,
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(split_manifest, indent=2) + "\n")
    print(f"Run directory: {run_dir}", flush=True)
    print(f"Frozen GSP IDs: {gsp_ids}", flush=True)
    print(f"UTC chronological split with 8-hour target embargo: {SPLITS}", flush=True)

    class PreparedDataModule(PVNetDataModule):
        """Avoid rebuilding the sampler datasets after the preflight pass."""

        _already_setup = False

        def setup(self, stage: str | None = None) -> None:
            if self._already_setup:
                return
            super().setup(stage)
            self._already_setup = True

    datamodule = PreparedDataModule(
        configuration=str(sampler_path),
        train_periods=period(train_start, train_end),
        val_periods=period(val_start, val_end),
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        prefetch_factor=2 if NUM_WORKERS else None,
        persistent_workers=bool(NUM_WORKERS),
        pin_memory=torch.cuda.is_available(),
        seed=SEED,
    )
    model = instantiate(model_config)
    datamodule.setup("fit")
    if len(datamodule.train_dataset) < BATCH_SIZE:
        raise ValueError(
            f"Only {len(datamodule.train_dataset)} training samples; need at least {BATCH_SIZE}."
        )
    if len(datamodule.val_dataset) == 0:
        raise ValueError("Validation split contains no available samples.")
    first_batch = next(iter(datamodule.train_dataloader()))
    validate_batch_against_config(first_batch, model.model)
    print(
        f"Train samples={len(datamodule.train_dataset)}; validation samples={len(datamodule.val_dataset)}; "
        f"first train batch validated; accelerator={'CUDA' if torch.cuda.is_available() else 'CPU'}",
        flush=True,
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(run_dir / "checkpoints"),
        filename="best-epoch{epoch:02d}-step{step}",
        monitor="quantile_loss/val",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    early_stopping = EarlyStopping(
        monitor="quantile_loss/val",
        mode="min",
        patience=EARLY_STOPPING_PATIENCE,
        min_delta=0.001,
        check_on_train_epoch_end=False,
    )
    trainer = Trainer(
        accelerator="auto",
        devices=1,
        max_epochs=MAX_EPOCHS,
        min_epochs=3,
        callbacks=[checkpoint_callback, early_stopping, ModelSummary(max_depth=2)],
        logger=False,
        enable_checkpointing=True,
        enable_progress_bar=True,
        log_every_n_steps=25,
        num_sanity_val_steps=0,
        deterministic=False,
        default_root_dir=str(run_dir),
    )
    trainer.fit(model=model, datamodule=datamodule)
    best_path = checkpoint_callback.best_model_path
    if not best_path or not Path(best_path).is_file():
        raise FileNotFoundError("Training finished without a best validation checkpoint.")
    print(
        f"Training complete: epochs={trainer.current_epoch}; best validation checkpoint={best_path}; "
        f"best quantile loss={checkpoint_callback.best_model_score}",
        flush=True,
    )

    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Construct the test dataset only after best-checkpoint selection is over.
    test_dataset = PVNetDataset(
        str(sampler_path), time_periods=period(test_start, test_end)
    )
    if len(test_dataset) == 0:
        raise ValueError("Held-out test split contains no available samples.")
    test_report = test_metrics(model, test_dataset, device)
    result = {
        "run": split_manifest,
        "best_checkpoint": best_path,
        "best_validation_quantile_loss": float(checkpoint_callback.best_model_score),
        "training_epochs_completed": int(trainer.current_epoch),
        "test": test_report,
    }
    report_path = run_dir / "test_metrics.json"
    report_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"Held-out test evaluation complete. Metrics: {report_path}", flush=True)
    print(json.dumps(test_report["pooled"], indent=2), flush=True)


if __name__ == "__main__":
    main()
