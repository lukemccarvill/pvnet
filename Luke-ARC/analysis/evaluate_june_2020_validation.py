"""Evaluate the saved best June pilot checkpoint on its validation period."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import ocf_blosc2  # noqa: F401  (registers the public archive's Zarr codec)
import torch
from hydra.utils import instantiate
from ocf_data_sampler.torch_datasets.pvnet_dataset import PVNetDataset
from omegaconf import OmegaConf


ARC_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ARC_DIR.parent
sys.path.insert(0, str(ARC_DIR / "training"))
from train_june_2020_top10 import SPLITS, test_metrics  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dir",
        nargs="?",
        default=None,
        help="Run output directory; defaults to PVNET_RUN_DIR.",
    )
    args = parser.parse_args()
    run_dir_text = args.run_dir or os.environ.get("PVNET_RUN_DIR", "")
    if not run_dir_text:
        parser.error("provide run_dir or set PVNET_RUN_DIR")
    run_dir = Path(run_dir_text).expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")

    training_report: dict[str, Any] = json.loads((run_dir / "test_metrics.json").read_text())
    checkpoint_path = Path(training_report["best_checkpoint"])
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Best checkpoint is missing: {checkpoint_path}")
    sampler_path = run_dir / "sampler_config.yaml"
    model_config_path = run_dir / "model_config.yaml"
    for path in (sampler_path, model_config_path):
        if not path.is_file():
            raise FileNotFoundError(f"Saved run config is missing: {path}")

    model = instantiate(OmegaConf.load(model_config_path))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    val_start, val_end = SPLITS["validation"]
    dataset = PVNetDataset(
        str(sampler_path), time_periods=[(val_start, val_end)]
    )
    if len(dataset) == 0:
        raise ValueError("Validation period contains no available samples.")
    print(f"Run: {run_dir}", flush=True)
    print(f"Checkpoint: {checkpoint_path}", flush=True)
    print(f"Validation origins: {val_start} to {val_end} UTC", flush=True)
    metrics = test_metrics(model, dataset, device)
    output = {
        "partition": "validation",
        "run_manifest": training_report["run"],
        "best_checkpoint": str(checkpoint_path),
        "metrics": metrics,
    }
    output_path = run_dir / "validation_metrics.json"
    output_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(f"Validation metrics: {output_path}", flush=True)
    print(json.dumps(metrics["pooled"], indent=2), flush=True)


if __name__ == "__main__":
    main()
