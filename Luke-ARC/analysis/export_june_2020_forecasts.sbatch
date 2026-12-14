#!/bin/bash
#SBATCH --job-name=pvnet-june-traces
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=pvnet-june-traces-%j.out

set -euo pipefail

if [[ -z "${PVNET_DATA_ROOT:-}" || -z "${PVNET_VENV:-}" || ! -x "${PVNET_VENV}/bin/python" ]]; then
    echo "Set PVNET_DATA_ROOT and PVNET_VENV before submitting." >&2
    exit 2
fi
if [[ -z "${PVNET_RUN_DIR:-}" || ! -d "$PVNET_RUN_DIR" ]]; then
    echo "Set PVNET_RUN_DIR to the completed June pilot run directory." >&2
    exit 2
fi

SUBMIT_DIR="${SLURM_SUBMIT_DIR:?Submit from the PVNet repository root}"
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
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
# This is a post-training export. Force CPU to avoid CUDA 13 / older GPU
# architecture incompatibilities on nodes such as those with Quadro RTX 8000.
export CUDA_VISIBLE_DEVICES=""
"$PVNET_VENV/bin/python" -u "$REPO_ROOT/Luke-ARC/analysis/export_june_2020_forecasts.py" "$PVNET_RUN_DIR"
