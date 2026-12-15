#!/bin/bash
#SBATCH --job-name=pvnet-raster-check
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=pvnet-raster-check-%j.out

set -euo pipefail

if [[ -z "${PVNET_DATA_ROOT:-}" ]]; then
    echo "Set PVNET_DATA_ROOT before submitting." >&2
    exit 2
fi
if [[ -z "${PVNET_VENV:-}" || ! -x "${PVNET_VENV}/bin/python" ]]; then
    echo "Set PVNET_VENV to the prepared PVNet environment before submitting." >&2
    exit 2
fi

SUBMIT_DIR="${SLURM_SUBMIT_DIR:?Submit from the PVNet repository or Luke-ARC directory}"
if [[ -f "$SUBMIT_DIR/pyproject.toml" ]]; then
    REPO_ROOT="$SUBMIT_DIR"
elif [[ -f "$SUBMIT_DIR/../pyproject.toml" ]]; then
    REPO_ROOT="$(cd "$SUBMIT_DIR/.." && pwd)"
else
    echo "Could not locate PVNet repository from SLURM_SUBMIT_DIR=$SUBMIT_DIR" >&2
    exit 2
fi

cd "$REPO_ROOT"
export PYTHONUNBUFFERED=1
"${PVNET_VENV}/bin/python" -u \
    "$REPO_ROOT/Luke-ARC/validation/check_top10_month_raster_values.py" \
    --months 2020-06 2020-07 2020-08
