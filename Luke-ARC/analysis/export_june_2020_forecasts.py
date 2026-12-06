"""Export validation and test forecast traces from the saved June pilot checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import ocf_blosc2  # noqa: F401 (registers the public archive's Zarr codec)
import torch
from hydra.utils import instantiate
from ocf_data_sampler.torch_datasets.pvnet_dataset import PVNetDataset
from ocf_data_sampler.torch_datasets.utils.torch_batch_utils import copy_batch_to_device
from omegaconf import OmegaConf

from pvnet.datamodule import collate_fn


ARC_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ARC_DIR.parent
SPLITS = {
    "validation": ("2020-06-21 00:00:00", "2020-06-25 15:30:00"),
    "test": ("2020-06-26 00:00:00", "2020-06-30 15:30:00"),
}
FORECAST_MINUTES = 480
BATCH_SIZE = 16


def get_run_dir(argument: str | None) -> Path:
    run_text = argument or os.environ.get("PVNET_RUN_DIR", "")
    if not run_text:
        raise ValueError("Provide run_dir or set PVNET_RUN_DIR.")
    run_dir = Path(run_text).expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
    return run_dir


def sample_shape(sample: dict[str, Any]) -> tuple[Any, ...]:
    """Bucket shape-variable samples so OCF's collate function can stack them."""
    return (
        tuple(sample["nwp"]["ukv"]["nwp"].shape),
        tuple(sample["satellite_actual"].shape),
        tuple(sample["generation"].shape),
    )


def export_split(
    model: Any,
    dataset: PVNetDataset,
    split_name: str,
    writer: csv.DictWriter,
    device: torch.device,
    quantile_indices: dict[str, int],
) -> int:
    """Run inference and stream one CSV row per GSP, origin, and forecast lead."""
    pending: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    rows_written = 0
    model.eval()

    def flush(samples: list[dict[str, Any]]) -> None:
        nonlocal rows_written
        batch = copy_batch_to_device(collate_fn(samples), device)
        with torch.inference_mode():
            prediction = model.model(batch).detach().cpu()
            targets = batch["generation"][:, -FORECAST_MINUTES // 30 :].detach().cpu()
            ids = batch["location_id"].detach().cpu().tolist()

        for i, (sample, gid) in enumerate(zip(samples, ids)):
            origin = datetime.fromtimestamp(float(sample["t0"]), tz=timezone.utc)
            for lead_index in range(prediction.shape[1]):
                valid_time = origin + timedelta(minutes=30 * (lead_index + 1))
                writer.writerow({
                    "split": split_name,
                    "gsp_id": int(gid),
                    "origin_utc": origin.isoformat(),
                    "valid_time_utc": valid_time.isoformat(),
                    "lead_minutes": 30 * (lead_index + 1),
                    "actual_capacity_fraction": float(targets[i, lead_index]),
                    "p10_capacity_fraction": float(prediction[i, lead_index, quantile_indices["p10"]]),
                    "p50_capacity_fraction": float(prediction[i, lead_index, quantile_indices["p50"]]),
                    "p90_capacity_fraction": float(prediction[i, lead_index, quantile_indices["p90"]]),
                })
                rows_written += 1

    for index in range(len(dataset)):
        sample = dataset[index]
        bucket = pending[sample_shape(sample)]
        bucket.append(sample)
        if len(bucket) >= BATCH_SIZE:
            flush(bucket)
            bucket.clear()
        if (index + 1) % 500 == 0:
            print(f"{split_name}: samples processed {index + 1}/{len(dataset)}", flush=True)
    for bucket in pending.values():
        if bucket:
            flush(bucket)
    print(f"{split_name}: exported {rows_written} forecast rows", flush=True)
    return rows_written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", help="Completed model run directory; defaults to PVNET_RUN_DIR")
    args = parser.parse_args()
    run_dir = get_run_dir(args.run_dir)

    training_report = json.loads((run_dir / "test_metrics.json").read_text())
    checkpoint_path = Path(training_report["best_checkpoint"])
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Saved best checkpoint not found: {checkpoint_path}")
    model_config = run_dir / "model_config.yaml"
    sampler_config = run_dir / "sampler_config.yaml"
    for path in (model_config, sampler_config):
        if not path.is_file():
            raise FileNotFoundError(f"Saved run configuration not found: {path}")

    model = instantiate(OmegaConf.load(model_config))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    quantiles = [float(q) for q in model.model.output_quantiles]
    quantile_indices = {}
    for key, target_q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
        matches = [i for i, q in enumerate(quantiles) if abs(q - target_q) < 1e-8]
        if len(matches) != 1:
            raise ValueError(f"Model must have exactly one {key} quantile; got {quantiles}")
        quantile_indices[key] = matches[0]

    output_path = run_dir / "forecast_traces.csv"
    fields = [
        "split", "gsp_id", "origin_utc", "valid_time_utc", "lead_minutes",
        "actual_capacity_fraction", "p10_capacity_fraction", "p50_capacity_fraction",
        "p90_capacity_fraction",
    ]
    total_rows = 0
    with output_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for split_name, (start, end) in SPLITS.items():
            dataset = PVNetDataset(str(sampler_config), time_periods=[(start, end)])
            print(f"Run: {run_dir}", flush=True)
            print(f"Checkpoint: {checkpoint_path}", flush=True)
            print(f"Device: {device}; split={split_name}; samples={len(dataset)}", flush=True)
            total_rows += export_split(
                model, dataset, split_name, writer, device, quantile_indices
            )
    metadata = {
        "description": "Forecast traces from the saved best-validation checkpoint.",
        "target_units": "PV_Live generation divided by time-varying capacity_mwp (capacity fraction)",
        "quantiles": quantiles,
        "forecast_minutes": FORECAST_MINUTES,
        "row_count": total_rows,
        "splits": SPLITS,
        "checkpoint": str(checkpoint_path),
    }
    metadata_path = run_dir / "forecast_traces_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Forecast traces: {output_path}", flush=True)
    print(f"Metadata: {metadata_path}", flush=True)


if __name__ == "__main__":
    main()
