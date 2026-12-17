"""Train/evaluate the frozen June-train, July-validation, August-test pilot."""

from __future__ import annotations

import csv
import json
import os
import shutil
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import ocf_blosc2  # noqa: F401 (registers the public archive's Zarr codec)
import pandas as pd
import torch
import yaml
from hydra.utils import instantiate
from lightning.pytorch import LightningDataModule, Trainer, seed_everything
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, ModelSummary
from ocf_data_sampler.torch_datasets.pvnet_dataset import PVNetDataset
from ocf_data_sampler.torch_datasets.utils.torch_batch_utils import copy_batch_to_device
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from pvnet.datamodule import collate_fn
from pvnet.utils import validate_batch_against_config


REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG_PATH = REPO_ROOT / "Luke-ARC/configs/late_fusion_8h_scaleup.yaml"
MIDAS_MODEL_CONFIG_PATH = REPO_ROOT / "Luke-ARC/configs/late_fusion_8h_scaleup_midas.yaml"
SAMPLER_TEMPLATE_PATH = REPO_ROOT / "Luke-ARC/configs/sampler_2020_8h_scaleup.yaml"
MONTHS = {"train": "2020_06", "validation": "2020_07", "test": "2020_08"}
SEED = 2727831
BATCH_SIZE = 16
MAX_EPOCHS = 12
EARLY_STOPPING_PATIENCE = 7
FORECAST_MINUTES = 480
NUM_WORKERS = int(os.environ.get("PVNET_NUM_WORKERS", "0"))


def require_paths(paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Required pilot inputs are missing:\n" + "\n".join(missing))


def resolve_inputs(data_root: Path) -> tuple[dict[str, dict[str, Path]], Path, Path]:
    """Resolve the staged month stores and frozen cohort/split manifests."""
    dirs = {
        "2020_06": data_root / "scaleup_2020_june",
        "2020_07": data_root / "scaleup_2020_satellite" / "2020_07",
        "2020_08": data_root / "scaleup_2020_satellite" / "2020_08",
    }
    stores = {
        "2020_06": {
            "satellite": dirs["2020_06"] / "satellite_top10_june_2020_public_sampler.zarr",
            "ukv": dirs["2020_06"] / "ukv_top10_june_2020_h120_f480_sampler.zarr",
            "generation": dirs["2020_06"] / "pvlive_top10_june_2020_h120_f480.zarr",
        },
        "2020_07": {
            "satellite": dirs["2020_07"] / "satellite_top10_2020_07_public_sampler.zarr",
            "ukv": data_root / "scaleup_2020_2021_ukv_all_gsps"
            / "20200701T0000Z_20200801T0000Z/ukv_all_gsps_32px_h120_f480_sampler.zarr",
            "generation": data_root / "scaleup_2020_pvlive/2020_07"
            / "pvlive_top10_2020_07_h120_f480.zarr",
        },
        "2020_08": {
            "satellite": dirs["2020_08"] / "satellite_top10_2020_08_public_sampler.zarr",
            "ukv": data_root / "scaleup_2020_2021_ukv_all_gsps"
            / "20200801T0000Z_20200901T0000Z/ukv_all_gsps_32px_h120_f480_sampler.zarr",
            "generation": data_root / "scaleup_2020_pvlive/2020_08"
            / "pvlive_top10_2020_08_h120_f480.zarr",
        },
    }

    cohort_manifest = dirs["2020_06"] / "top10_gsp_latest_capacity.json"
    split_csv = data_root / "coverage_audit" / "three_month_pilot_split" / "three_month_selected_origins.csv"
    store_paths = [path for month_paths in stores.values() for path in month_paths.values()]
    require_paths([*store_paths, cohort_manifest, split_csv])
    return stores, cohort_manifest, split_csv


def runtime_sampler_config(month: str, paths: dict[str, Path], run_dir: Path) -> Path:
    config = yaml.safe_load(SAMPLER_TEMPLATE_PATH.read_text())
    config["input_data"]["satellite"]["zarr_path"] = str(paths["satellite"])
    config["input_data"]["nwp"]["ukv"]["zarr_path"] = str(paths["ukv"])
    config["input_data"]["generation"]["zarr_path"] = str(paths["generation"])
    output = run_dir / f"sampler_config_{month}.yaml"
    output.write_text(yaml.safe_dump(config, sort_keys=False))
    return output


class ExactOriginDataset(Dataset):
    """Expose only the month/GSP/origin rows frozen by the split audit."""

    def __init__(
        self,
        config_path: Path,
        rows: pd.DataFrame,
        midas_features_path: Path | None = None,
    ):
        self.dataset = PVNetDataset(str(config_path))
        self.origins = [
            (pd.Timestamp(value).tz_localize(None), int(gid))
            for value, gid in rows[["t0_utc", "gsp_id"]].itertuples(index=False, name=None)
        ]
        if not self.origins:
            raise ValueError(f"No selected origins for config {config_path.name}")
        self.midas_features: dict[tuple[int, int], np.ndarray] = {}
        if midas_features_path is not None:
            frame = pd.read_parquet(midas_features_path)
            frame["gsp_id"] = pd.to_numeric(frame.gsp_id, errors="raise").astype(int)
            # Do not cast pandas' datetime array directly to int64 here: recent
            # pandas versions may store it at microsecond resolution, while
            # Timestamp.value is always nanoseconds. Normalize every key via
            # Timestamp.value so the Parquet and frozen-origin keys agree.
            frame["t0_ns"] = pd.to_datetime(frame.t0_utc, utc=True).map(
                lambda value: int(value.value)
            )
            frame["valid"] = frame.valid.astype(bool)
            required = {
                "gsp_id", "t0_ns", "distance_km", "valid", "ghi_w_m2_hourly_mean",
                "east_km", "north_km", "age_minutes",
            }
            missing = required - set(frame.columns)
            if missing:
                raise ValueError(f"MIDAS feature parquet is missing columns: {sorted(missing)}")
            for (gid, t0_ns), stations in frame.groupby(["gsp_id", "t0_ns"], sort=False):
                stations = stations.sort_values("distance_km").head(8)
                if len(stations) > 8:
                    raise ValueError(f"Expected at most eight MIDAS stations for GSP {gid}")
                tokens = np.zeros((8, 5), dtype=np.float32)
                for i, station in enumerate(stations.itertuples(index=False)):
                    if not station.valid:
                        continue
                    values = np.asarray([
                        station.ghi_w_m2_hourly_mean / 1000.0,
                        station.east_km / 500.0,
                        station.north_km / 500.0,
                        station.age_minutes / 180.0,
                        1.0,
                    ], dtype=np.float32)
                    if not np.isfinite(values).all():
                        raise ValueError(f"Non-finite valid MIDAS feature for GSP {gid}")
                    tokens[i] = values
                self.midas_features[(int(gid), int(t0_ns))] = tokens
            missing_origins = [
                (gid, int(pd.Timestamp(t0).value))
                for t0, gid in self.origins
                if (gid, int(pd.Timestamp(t0).value)) not in self.midas_features
            ]
            if missing_origins:
                raise ValueError(
                    f"MIDAS feature table lacks {len(missing_origins)} selected origins; "
                    f"first missing keys: {missing_origins[:5]}"
                )
        # Fail at setup, before a lengthy training job, if the sampler does not
        # recognize any origin from the audited list.
        for t0, gid in self.origins:
            self.dataset.validate_sample_request(t0, gid)

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(self, index: int) -> dict[str, Any]:
        t0, gid = self.origins[index]
        sample = self.dataset.get_sample(t0, gid)
        if self.midas_features:
            sample["midas_station"] = self.midas_features[(gid, int(pd.Timestamp(t0).value))]
        return sample


class ThreeMonthDataModule(LightningDataModule):
    def __init__(
        self,
        config_paths: dict[str, Path],
        origin_rows: pd.DataFrame,
        midas_features_path: Path | None = None,
    ):
        super().__init__()
        self.config_paths = config_paths
        self.origin_rows = origin_rows
        self.midas_features_path = midas_features_path
        self.loader_args = {
            "batch_size": BATCH_SIZE,
            "num_workers": NUM_WORKERS,
            "collate_fn": collate_fn,
            "pin_memory": torch.cuda.is_available(),
            "prefetch_factor": 2 if NUM_WORKERS else None,
            "persistent_workers": bool(NUM_WORKERS),
            "multiprocessing_context": "spawn" if NUM_WORKERS else None,
        }

    def setup(self, stage: str | None = None) -> None:
        if hasattr(self, "train_dataset"):
            return
        self.train_dataset = ExactOriginDataset(
            self.config_paths["2020_06"], self.origin_rows[self.origin_rows.month == "2020_06"],
            self.midas_features_path,
        )
        self.val_dataset = ExactOriginDataset(
            self.config_paths["2020_07"], self.origin_rows[self.origin_rows.month == "2020_07"],
            self.midas_features_path,
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.train_dataset, shuffle=True, drop_last=True, **self.loader_args)

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.val_dataset, shuffle=False, drop_last=False, **self.loader_args)


def sample_shape(sample: dict[str, Any]) -> tuple[Any, ...]:
    return (
        tuple(sample["nwp"]["ukv"]["nwp"].shape),
        tuple(sample["satellite_actual"].shape),
        tuple(sample["generation"].shape),
    )


def evaluate_test(model: Any, dataset: ExactOriginDataset, device: torch.device) -> dict[str, Any]:
    """Calculate August metrics, batching only samples with compatible shapes."""
    quantiles = [float(q) for q in model.model.output_quantiles]
    median_idx = min(range(len(quantiles)), key=lambda idx: abs(quantiles[idx] - 0.5))
    forecast_len = FORECAST_MINUTES // 30
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    sums: dict[str, dict[str, Any]] = {}

    def flush(samples: list[dict[str, Any]]) -> None:
        batch = copy_batch_to_device(collate_fn(samples), device)
        with torch.inference_mode():
            predictions = model.model(batch)
            targets = batch["generation"][:, -forecast_len:]
            error = predictions - targets.unsqueeze(-1)
            q = torch.as_tensor(quantiles, dtype=targets.dtype, device=device).view(1, 1, -1)
            pinball = 2 * torch.maximum(q * (-error), (q - 1) * (-error))
            ids = batch["location_id"].detach().cpu().tolist()
        for idx, gid in enumerate(ids):
            key = str(int(gid))
            stats = sums.setdefault(key, {
                "n": 0,
                "mae": np.zeros(forecast_len),
                "mse": np.zeros(forecast_len),
                "pinball": np.zeros(forecast_len),
            })
            err = error[idx, :, median_idx]
            stats["n"] += 1
            stats["mae"] += err.abs().detach().cpu().numpy()
            stats["mse"] += err.square().detach().cpu().numpy()
            stats["pinball"] += pinball[idx].mean(dim=-1).detach().cpu().numpy()

    model.eval()
    for idx in range(len(dataset)):
        sample = dataset[idx]
        bucket = buckets[sample_shape(sample)]
        bucket.append(sample)
        if len(bucket) == BATCH_SIZE:
            flush(bucket)
            bucket.clear()
        if (idx + 1) % 500 == 0:
            print(f"Test metric samples read: {idx + 1}/{len(dataset)}", flush=True)
    for bucket in buckets.values():
        if bucket:
            flush(bucket)

    def summarize(stats: dict[str, Any]) -> dict[str, Any]:
        n = int(stats["n"])
        mae, mse, pinball = (stats[name] / n for name in ("mae", "mse", "pinball"))
        return {
            "samples": n,
            "overall_mae": float(mae.mean()),
            "overall_mse": float(mse.mean()),
            "overall_pinball_loss": float(pinball.mean()),
            "lead_minutes": [30 * (idx + 1) for idx in range(forecast_len)],
            "mae_by_lead": mae.tolist(),
            "mse_by_lead": mse.tolist(),
            "pinball_loss_by_lead": pinball.tolist(),
        }

    pooled: dict[str, Any] = {
        "n": sum(value["n"] for value in sums.values()),
        **{
            name: sum((value[name] for value in sums.values()), np.zeros(forecast_len))
            for name in ("mae", "mse", "pinball")
        },
    }
    return {
        "quantiles": quantiles,
        "pooled": summarize(pooled),
        "by_gsp": {
            gid: summarize(stats)
            for gid, stats in sorted(sums.items(), key=lambda item: int(item[0]))
        },
    }


def export_test_traces(
    model: Any,
    dataset: ExactOriginDataset,
    output_path: Path,
    device: torch.device,
) -> int:
    quantiles = [float(q) for q in model.model.output_quantiles]
    quantile_indices = {}
    for key, target in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
        matches = [i for i, q in enumerate(quantiles) if abs(q - target) < 1e-8]
        if len(matches) != 1:
            raise ValueError(f"Expected one {key} quantile; model has {quantiles}")
        quantile_indices[key] = matches[0]

    fields = [
        "split", "gsp_id", "origin_utc", "valid_time_utc", "lead_minutes",
        "actual_capacity_fraction", "p10_capacity_fraction", "p50_capacity_fraction",
        "p90_capacity_fraction",
    ]
    pending: dict[tuple[Any, ...], list[tuple[dict[str, Any], int]]] = defaultdict(list)
    rows_written = 0
    model.eval()
    with output_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()

        def flush(items: list[tuple[dict[str, Any], int]]) -> None:
            nonlocal rows_written
            samples = [sample for sample, _ in items]
            gids = [gid for _, gid in items]
            batch = copy_batch_to_device(collate_fn(samples), device)
            with torch.inference_mode():
                prediction = model.model(batch).detach().cpu()
                actual = batch["generation"][:, -FORECAST_MINUTES // 30 :].detach().cpu()
            for i, (sample, gid) in enumerate(zip(samples, gids)):
                origin = datetime.fromtimestamp(float(sample["t0"]), tz=timezone.utc)
                for lead in range(prediction.shape[1]):
                    valid_time = origin + timedelta(minutes=30 * (lead + 1))
                    writer.writerow({
                        "split": "test",
                        "gsp_id": gid,
                        "origin_utc": origin.isoformat(),
                        "valid_time_utc": valid_time.isoformat(),
                        "lead_minutes": 30 * (lead + 1),
                        "actual_capacity_fraction": float(actual[i, lead]),
                        "p10_capacity_fraction": float(prediction[i, lead, quantile_indices["p10"]]),
                        "p50_capacity_fraction": float(prediction[i, lead, quantile_indices["p50"]]),
                        "p90_capacity_fraction": float(prediction[i, lead, quantile_indices["p90"]]),
                    })
                    rows_written += 1

        for idx in range(len(dataset)):
            sample = dataset[idx]
            gid = dataset.origins[idx][1]
            key = sample_shape(sample)
            pending[key].append((sample, gid))
            if len(pending[key]) >= BATCH_SIZE:
                flush(pending[key])
                pending[key].clear()
            if (idx + 1) % 500 == 0:
                print(f"Test samples read: {idx + 1}/{len(dataset)}", flush=True)
        for items in pending.values():
            if items:
                flush(items)
    return rows_written


def main() -> None:
    data_root_text = os.environ.get("PVNET_DATA_ROOT", "").strip()
    if not data_root_text:
        raise RuntimeError("Set PVNET_DATA_ROOT before submitting this job.")
    data_root = Path(data_root_text).expanduser().resolve()
    midas_features_text = os.environ.get("PVNET_MIDAS_FEATURES", "").strip()
    midas_features_path = Path(midas_features_text).expanduser().resolve() if midas_features_text else None
    if midas_features_path is not None:
        require_paths([midas_features_path])
    stores, cohort_path, split_path = resolve_inputs(data_root)
    cohort = json.loads(cohort_path.read_text())
    gsp_ids = [int(row["gsp_id"]) for row in cohort["selected_gsps"]]
    if len(gsp_ids) != 10 or len(set(gsp_ids)) != 10:
        raise ValueError(f"Expected ten unique frozen GSP IDs, got {gsp_ids}")

    rows = pd.read_csv(split_path)
    required_columns = {"month", "split", "t0_utc", "gsp_id"}
    if not required_columns.issubset(rows.columns):
        raise ValueError(f"Selected-origin CSV needs columns {sorted(required_columns)}")
    rows["gsp_id"] = pd.to_numeric(rows["gsp_id"], errors="raise").astype(int)
    rows["t0_utc"] = pd.to_datetime(rows["t0_utc"], utc=True)
    if set(rows.gsp_id.unique()) != set(gsp_ids):
        raise ValueError("Selected-origin GSP IDs differ from the frozen top-10 manifest")
    expected = {"train": "2020_06", "validation": "2020_07", "test": "2020_08"}
    if set(rows.split.unique()) != set(expected):
        raise ValueError(f"Unexpected split labels in selected-origin CSV: {sorted(rows.split.unique())}")
    duplicates = rows.duplicated(["split", "month", "gsp_id", "t0_utc"])
    if duplicates.any():
        raise ValueError(f"Duplicate selected origins found:\n{rows.loc[duplicates].head()}")
    expected_counts = {"train": 1416, "validation": 1410, "test": 1487}
    for split, month in expected.items():
        subset = rows[rows.split == split]
        if subset.empty or set(subset.month.unique()) != {month}:
            raise ValueError(f"Expected nonempty {split} rows only from {month}")
        counts = subset.groupby("gsp_id").size()
        if set(counts.index) != set(gsp_ids) or counts.nunique() != 1:
            raise ValueError(f"{split} origin counts are not balanced across the frozen cohort")
        if int(counts.iloc[0]) != expected_counts[split]:
            raise ValueError(
                f"Expected {expected_counts[split]} {split} origins per GSP from the reviewed "
                f"split, found {int(counts.iloc[0])}"
            )

    run_id = datetime.now(timezone.utc).strftime("three_month_top10_%Y%m%dT%H%M%SZ")
    run_dir = data_root / "scaleup_2020_three_month" / "model_runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    sampler_configs = {
        month: runtime_sampler_config(month, stores[month], run_dir) for month in stores
    }
    selected_model_config = MIDAS_MODEL_CONFIG_PATH if midas_features_path else MODEL_CONFIG_PATH
    model_config = OmegaConf.create(yaml.safe_load(selected_model_config.read_text()))
    model_config.model.location_id_mapping = {gid: index for index, gid in enumerate(gsp_ids)}
    model_config_path = run_dir / "model_config.yaml"
    OmegaConf.save(model_config, model_config_path)
    shutil.copy2(split_path, run_dir / "selected_origins.csv")
    shutil.copy2(cohort_path, run_dir / "top10_gsp_manifest.json")
    shutil.copy2(data_root / "coverage_audit/three_month_pilot_split/three_month_split_manifest.json",
                 run_dir / "split_manifest.json")
    if midas_features_path is not None:
        feature_manifest = midas_features_path.with_name("midas_feature_manifest.json")
        if feature_manifest.is_file():
            shutil.copy2(feature_manifest, run_dir / "midas_feature_manifest.json")

    run_manifest = {
        "purpose": "three-month plumbing pilot; not a final skill evaluation",
        "split_months": {"train": "2020-06", "validation": "2020-07", "test": "2020-08"},
        "split_origin_csv": str(split_path),
        "split_origin_counts_per_gsp": {
            split: int(rows[rows.split == split].groupby("gsp_id").size().iloc[0])
            for split in expected
        },
        "gsp_ids": gsp_ids,
        "forecast_minutes": FORECAST_MINUTES,
        "quantiles": [0.1, 0.5, 0.9],
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "data_stores": {month: {name: str(path) for name, path in values.items()}
                        for month, values in stores.items()},
        "midas_availability_rule": "provisional any-station rule from split manifest",
        "midas_station_features": str(midas_features_path) if midas_features_path else None,
        "model_config": str(selected_model_config),
        "midas_token_schema": (
            ["ghi_w_m2_div_1000", "east_km_div_500", "north_km_div_500",
             "age_minutes_div_180", "valid_mask"] if midas_features_path else None
        ),
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n")
    print(f"Run directory: {run_dir}", flush=True)
    print(f"Frozen GSP IDs: {gsp_ids}", flush=True)
    print(f"Exact origin counts per split: {run_manifest['split_origin_counts_per_gsp']}", flush=True)

    seed_everything(SEED, workers=True)
    datamodule = ThreeMonthDataModule(sampler_configs, rows, midas_features_path)
    datamodule.setup("fit")
    if len(datamodule.train_dataset) < BATCH_SIZE:
        raise ValueError(f"Only {len(datamodule.train_dataset)} training origins")
    if len(datamodule.val_dataset) == 0:
        raise ValueError("Validation split contains no origins")

    model = instantiate(model_config)
    first_batch = next(iter(datamodule.train_dataloader()))
    validate_batch_against_config(first_batch, model.model)
    print(
        f"Train={len(datamodule.train_dataset)}; validation={len(datamodule.val_dataset)}; "
        f"first train batch validated; accelerator={'CUDA' if torch.cuda.is_available() else 'CPU'}",
        flush=True,
    )
    if os.environ.get("PVNET_MIDAS_SMOKE_ONLY", "0") == "1":
        if midas_features_path is None:
            raise ValueError("PVNET_MIDAS_SMOKE_ONLY requires PVNET_MIDAS_FEATURES")
        smoke_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(smoke_device)
        first_batch = copy_batch_to_device(first_batch, smoke_device)
        model.train()
        prediction = model.model(first_batch)
        target = first_batch["generation"][:, -model.model.forecast_len :]
        loss = model._calculate_quantile_loss(prediction, target)
        if not torch.isfinite(loss):
            raise ValueError(f"MIDAS smoke loss is non-finite: {loss.item()}")
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        if not gradients or not all(torch.isfinite(grad).all() for grad in gradients):
            raise ValueError("MIDAS smoke pass produced missing or non-finite gradients")
        print(
            f"MIDAS plumbing smoke passed: prediction={tuple(prediction.shape)}, "
            f"loss={loss.item():.6f}, finite_grad_tensors={len(gradients)}",
            flush=True,
        )
        return

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(run_dir / "checkpoints"),
        filename="best-epoch{epoch:02d}-step{step}",
        monitor="quantile_loss/val",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    early_stopping = EarlyStopping(
        monitor="quantile_loss/val", mode="min", patience=EARLY_STOPPING_PATIENCE,
        min_delta=0.001, check_on_train_epoch_end=False,
    )
    trainer = Trainer(
        accelerator="auto", devices=1, max_epochs=MAX_EPOCHS, min_epochs=3,
        callbacks=[checkpoint_callback, early_stopping, ModelSummary(max_depth=2)],
        logger=False, enable_checkpointing=True, enable_progress_bar=True,
        log_every_n_steps=25, num_sanity_val_steps=0, deterministic=False,
        default_root_dir=str(run_dir),
    )
    trainer.fit(model=model, datamodule=datamodule)
    best_path = Path(checkpoint_callback.best_model_path)
    if not best_path.is_file():
        raise FileNotFoundError("Training ended without a best July-validation checkpoint")
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    # Do not construct/read the August test samples until checkpoint selection
    # from July validation has finished.
    test_rows = rows[rows.split == "test"]
    test_dataset = ExactOriginDataset(sampler_configs["2020_08"], test_rows, midas_features_path)
    test_report = evaluate_test(model, test_dataset, device)
    trace_path = run_dir / "test_forecast_traces.csv"
    trace_count = export_test_traces(model, test_dataset, trace_path, device)
    expected_trace_count = len(test_dataset) * (FORECAST_MINUTES // 30)
    if trace_count != expected_trace_count:
        raise ValueError(
            f"Expected {expected_trace_count} test forecast rows, wrote {trace_count}"
        )
    result = {
        "run": run_manifest,
        "best_checkpoint": str(best_path),
        "best_validation_quantile_loss": float(checkpoint_callback.best_model_score),
        "training_epochs_completed": int(trainer.current_epoch),
        "test": test_report,
        "test_forecast_trace_csv": str(trace_path),
        "test_forecast_trace_rows": trace_count,
        "forecast_trace_target_units": "PV_Live generation divided by time-varying capacity_mwp (capacity fraction)",
    }
    report_path = run_dir / "test_metrics.json"
    report_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (run_dir / "forecast_traces_metadata.json").write_text(json.dumps({
        "description": "August forecasts from the best July-validation checkpoint",
        "quantiles": [float(q) for q in model.model.output_quantiles],
        "forecast_minutes": FORECAST_MINUTES,
        "row_count": trace_count,
        "csv": str(trace_path),
        "checkpoint": str(best_path),
    }, indent=2) + "\n")
    print(f"Held-out August metrics: {report_path}", flush=True)
    print(f"August PV_Live comparison traces: {trace_path} ({trace_count} rows)", flush=True)
    print(json.dumps(test_report["pooled"], indent=2), flush=True)


if __name__ == "__main__":
    main()
