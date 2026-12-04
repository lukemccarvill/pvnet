"""Plot validation/test forecast-horizon errors from a June pilot result folder."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def load_metrics(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the existing test report and post-hoc validation report."""
    test_payload = json.loads((run_dir / "test_metrics.json").read_text())
    validation_payload = json.loads((run_dir / "validation_metrics.json").read_text())
    test_metrics = test_payload.get("test")
    validation_metrics = validation_payload.get("metrics")
    if not test_metrics or not validation_metrics:
        raise ValueError("Expected test_metrics.json['test'] and validation_metrics.json['metrics'].")
    return validation_metrics, test_metrics


def macro_metrics(metrics: dict[str, Any]) -> dict[str, np.ndarray]:
    """Calculate equal-weight averages across the ten GSPs for each lead."""
    rows = list(metrics["by_gsp"].values())
    if not rows:
        raise ValueError("No per-GSP metrics found.")
    horizons = rows[0]["lead_minutes"]
    for row in rows[1:]:
        if row["lead_minutes"] != horizons:
            raise ValueError("GSP metric records have inconsistent forecast leads.")
    return {
        "lead_minutes": np.asarray(horizons, dtype=float),
        "mae": np.mean([row["mae_by_lead"] for row in rows], axis=0),
        "persistence_mae": np.mean([row["persistence_mae_by_lead"] for row in rows], axis=0),
        "mse": np.mean([row["mse_by_lead"] for row in rows], axis=0),
        "persistence_mse": np.mean([row["persistence_mse_by_lead"] for row in rows], axis=0),
    }


def gsp_labels(run_dir: Path) -> dict[str, str]:
    """Map GSP IDs to readable names when the frozen manifest was copied locally."""
    path = run_dir / "top10_gsp_manifest.json"
    if not path.exists():
        return {}
    manifest = json.loads(path.read_text())
    return {
        str(row["gsp_id"]): str(row.get("gsp_name", row["gsp_id"]))
        for row in manifest.get("selected_gsps", [])
    }


def plot_split(
    split_name: str,
    metrics: dict[str, Any],
    labels: dict[str, str],
    output_dir: Path,
) -> list[dict[str, Any]]:
    """Create an equal-weight mean figure and a ten-panel GSP figure."""
    macro = macro_metrics(metrics)
    hours = macro["lead_minutes"] / 60
    gsp_ids = sorted(metrics["by_gsp"], key=int)
    if len(gsp_ids) != 10:
        raise ValueError(f"Expected metrics for ten GSPs; found {len(gsp_ids)}.")

    fig, axis = plt.subplots(figsize=(7.5, 5.2))
    axis.plot(hours, macro["mae"], color="#1f77b4", marker="o", label="PVNet p50")
    axis.plot(
        hours, macro["persistence_mae"], color="#444444", marker="o", linestyle="--",
        label="Persistence",
    )
    axis.set_title(f"June 2020 top-10 — {split_name}: equal-weight GSP mean")
    axis.set_xlabel("Forecast horizon (hours)")
    axis.set_ylabel("MAE (PVNet target units)")
    axis.set_xlim(0.25, 8.1)
    axis.set_xticks(np.arange(1, 9, 1))
    axis.grid(True, color="#d8d8d8", linewidth=0.6, alpha=0.8)
    axis.set_axisbelow(True)
    axis.legend(frameon=False)
    fig.tight_layout()
    output_path = output_dir / f"{split_name.lower()}_macro_mae.png"
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {output_path}")

    fig, axes = plt.subplots(2, 5, figsize=(15, 7), sharex=True, sharey=True)
    for axis, gid in zip(axes.flat, gsp_ids):
        row = metrics["by_gsp"][gid]
        axis.plot(hours, row["mae_by_lead"], color="#1f77b4", marker="o", label="PVNet p50")
        axis.plot(
            hours, row["persistence_mae_by_lead"], color="#444444", linestyle="--",
            marker="o", label="Persistence",
        )
        label = labels.get(gid, "")
        axis.set_title(f"GSP {gid}" + (f" · {label}" if label else ""))
        axis.set_xlim(0.25, 8.1)
        axis.set_xticks([1, 3, 5, 7])
        axis.grid(True, color="#d8d8d8", linewidth=0.6, alpha=0.8)
        axis.set_axisbelow(True)
    axes[0, 0].set_ylabel("MAE (PVNet target units)")
    axes[1, 0].set_ylabel("MAE (PVNet target units)")
    for axis in axes[1, :]:
        axis.set_xlabel("Forecast horizon (hours)")
    fig.legend(
        handles=[
            Line2D([0], [0], color="#1f77b4", linewidth=2, label="PVNet p50"),
            Line2D([0], [0], color="#444444", linewidth=2, linestyle="--", label="Persistence"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
    )
    fig.suptitle(f"June 2020 top-10 — {split_name}: per-GSP MAE", y=1.04)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output_path = output_dir / f"{split_name.lower()}_gsp_mae.png"
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {output_path}")

    output_rows: list[dict[str, Any]] = []
    for index, lead_minutes in enumerate(macro["lead_minutes"]):
        output_rows.append({
            "split": split_name,
            "group": "equal_weight_mean",
            "gsp_id": "",
            "lead_minutes": int(lead_minutes),
            "lead_hours": float(lead_minutes / 60),
            "mae": float(macro["mae"][index]),
            "persistence_mae": float(macro["persistence_mae"][index]),
            "mse": float(macro["mse"][index]),
            "persistence_mse": float(macro["persistence_mse"][index]),
        })
        for gid in gsp_ids:
            row = metrics["by_gsp"][gid]
            output_rows.append({
                "split": split_name,
                "group": labels.get(gid, gid),
                "gsp_id": gid,
                "lead_minutes": int(lead_minutes),
                "lead_hours": float(lead_minutes / 60),
                "mae": float(row["mae_by_lead"][index]),
                "persistence_mae": float(row["persistence_mae_by_lead"][index]),
                "mse": float(row["mse_by_lead"][index]),
                "persistence_mse": float(row["persistence_mse_by_lead"][index]),
            })
    return output_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Local folder containing the metrics JSON files")
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Results folder not found: {run_dir}")
    validation_metrics, test_metrics = load_metrics(run_dir)
    if set(validation_metrics["by_gsp"]) != set(test_metrics["by_gsp"]):
        raise ValueError("Validation and test reports contain different GSP IDs.")
    if validation_metrics["pooled"]["lead_minutes"] != test_metrics["pooled"]["lead_minutes"]:
        raise ValueError("Validation and test reports contain different forecast leads.")
    labels = gsp_labels(run_dir)
    rows = plot_split("Validation", validation_metrics, labels, run_dir)
    rows.extend(plot_split("Test", test_metrics, labels, run_dir))
    csv_path = run_dir / "forecast_horizon_mae.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
