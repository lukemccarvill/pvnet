"""Approximate Figure 1's validation nMAE curves from the saved paper crop.

The paper does not publish the plotted values as a table. This script detects
the colored line markers in the cropped figure and maps their pixel positions
to the printed axes. Results are approximate visual digitizations, not author
data. Overlapping curves share one pixel estimate at horizons where their
markers cannot be separated reliably.

Source: Fulton et al., ICLR 2024 TCCML workshop paper, Figure 1, page 4:
https://s3.us-east-1.amazonaws.com/climate-change-ai/papers/iclr2024/46/paper.pdf
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGE = REPO_ROOT / "Luke-ARC/results/paper_reference/paper_figure1_validation_gsp_nmae.png"
DEFAULT_OUTPUT = REPO_ROOT / "Luke-ARC/results/paper_reference/paper_validation_gsp_nmae_digitized.csv"

# Pixel-to-data calibration for the saved 1492x1110 crop. Horizontal ticks
# 1 and 8 hours are at x=344 and x=1414. Vertical ticks 0.025 and 0.032 are
# at y=894 and y=76. Values are intentionally approximate.
X_AT_1_HOUR = 344.0
X_AT_8_HOURS = 1414.0
Y_AT_0_025 = 894.0
Y_AT_0_032 = 76.0
HORIZONS = np.arange(0.5, 8.01, 0.5)

SERIES = {
    "EUMETSAT": "black",
    "IFS": "red_upper",
    "IFS + EUMETSAT": "red_lower",
    "UKV": "blue_upper",
    "UKV + EUMETSAT": "blue_lower",
    "UKV + IFS": "purple_upper",
    "UKV + IFS + EUMETSAT": "purple_lower",
}


def colour_masks(rgb: np.ndarray) -> dict[str, np.ndarray]:
    red, green, blue = np.moveaxis(rgb, -1, 0).astype(float)
    return {
        "red": (red > 150) & (green < 130) & (blue < 150) & (red > 1.4 * green),
        "blue": (blue > 120) & (red < 100) & (green < 180) & (blue > 0.9 * green),
        "purple": (red > 90) & (blue > 110) & (green < 130)
        & (red > 1.3 * green) & (blue > 1.15 * green),
        "black": (red < 75) & (green < 75) & (blue < 75),
    }


def detect_peaks(profile: np.ndarray, minimum: float = 1.6, min_distance: int = 8) -> list[int]:
    """Find strong local maxima with simple non-maximum suppression."""
    smooth = np.convolve(profile.astype(float), np.ones(3) / 3, mode="same")
    candidates = [
        idx for idx in range(1, len(smooth) - 1)
        if smooth[idx] >= minimum and smooth[idx] >= smooth[idx - 1]
        and smooth[idx] >= smooth[idx + 1]
    ]
    selected: list[int] = []
    for idx in sorted(candidates, key=lambda index: smooth[index], reverse=True):
        if all(abs(idx - old) >= min_distance for old in selected):
            selected.append(idx)
    return sorted(selected)


def pixel_centres(mask: np.ndarray, horizon: float, use_legend_clip: bool) -> list[float]:
    x_per_hour = (X_AT_8_HOURS - X_AT_1_HOUR) / 7
    x = int(round(X_AT_1_HOUR + (horizon - 1) * x_per_hour))
    y_start = 40
    y_end = 575 if use_legend_clip else 980
    # A narrow window around marker centres avoids mixing nearby coloured
    # lines; markers are at half-hour intervals in this source figure.
    profile = mask[y_start:y_end, x - 1:x + 2].sum(axis=1)
    peak_rows = detect_peaks(profile)
    centres = []
    for row in peak_rows:
        low = max(0, row - 2)
        high = min(len(profile), row + 3)
        weights = profile[low:high].astype(float)
        rows = np.arange(low, high)
        if weights.sum():
            centres.append(float(y_start + np.average(rows, weights=weights)))
    return centres


def y_to_nmae(y: float) -> float:
    pixels_per_0_001 = (Y_AT_0_025 - Y_AT_0_032) / 7
    return 0.025 + (Y_AT_0_025 - y) / pixels_per_0_001 * 0.001


def digitize(image_path: Path) -> list[dict[str, object]]:
    image = Image.open(image_path).convert("RGB")
    if image.size != (1492, 1110):
        raise ValueError(f"Expected the calibrated 1492x1110 source crop; got {image.size}")
    masks = colour_masks(np.asarray(image))
    rows: list[dict[str, object]] = []

    for horizon in HORIZONS:
        x = X_AT_1_HOUR + (horizon - 1) * (X_AT_8_HOURS - X_AT_1_HOUR) / 7
        clip_legend = x >= 900
        family_centres = {
            "red": pixel_centres(masks["red"], horizon, clip_legend),
            "blue": pixel_centres(masks["blue"], horizon, clip_legend),
            "purple": pixel_centres(masks["purple"], horizon, clip_legend),
            "black": pixel_centres(masks["black"], horizon, clip_legend),
        }
        # The upper line in each same-color pair is the NWP-only model; the
        # lower line includes satellite data. If the curves overlap, preserve
        # a shared estimate instead of implying a precise separation.
        for name, family in SERIES.items():
            centres = family_centres[family.replace("_upper", "").replace("_lower", "")]
            if family == "black":
                # The satellite-only line exits above the chart after 1.5 h;
                # later values cannot be read from this clipped figure.
                y_pixel = max(centres) if centres and horizon <= 1.5 else None
                status = "visible marker" if y_pixel is not None else "above plotted y-axis range"
            elif centres:
                ordered = sorted(centres)
                if len(ordered) == 1:
                    y_pixel = ordered[0]
                    status = "overlapping same-color curves; shared pixel estimate"
                else:
                    y_pixel = ordered[0] if family.endswith("upper") else ordered[-1]
                    status = "approximate pixel digitization"
            else:
                y_pixel = None
                status = "marker not resolved in source crop"
            rows.append({
                "model": name,
                "horizon_hours": float(horizon),
                "nmae": round(y_to_nmae(y_pixel), 6) if y_pixel is not None else "",
                "approximate": True,
                "digitization_status": status,
                "source_figure": "Fulton et al. 2024, Figure 1, page 4",
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE, help="Cropped source figure PNG")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output CSV path")
    args = parser.parse_args()
    rows = digitize(args.image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model", "horizon_hours", "nmae", "approximate", "digitization_status", "source_figure"]
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    resolved = sum(row["nmae"] != "" for row in rows)
    print(f"Wrote {len(rows)} curve points ({resolved} resolved) to {args.output}")
    print("All values are approximate image digitizations; verify against the figure before quantitative use.")


if __name__ == "__main__":
    main()
