#!/bin/bash
#SBATCH --job-name=pvnet-3mo-midas
#SBATCH --partition=medium
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --output=pvnet-3mo-midas-%j.out

set -euo pipefail

if [[ -z "${PVNET_DATA_ROOT:-}" ]]; then
    echo 'Set PVNET_DATA_ROOT before submitting.' >&2
    exit 2
fi
if [[ -z "${PVNET_VENV:-}" || ! -x "${PVNET_VENV}/bin/python" ]]; then
    echo 'Set PVNET_VENV to the prepared PVNet environment before submitting.' >&2
    exit 2
fi
if [[ -z "${PVNET_MIDAS_FEATURES:-}" || ! -s "$PVNET_MIDAS_FEATURES" ]]; then
    echo 'Set PVNET_MIDAS_FEATURES to the generated midas_station_features.parquet file.' >&2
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
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
"$PVNET_VENV/bin/python" -u "$REPO_ROOT/Luke-ARC/training/train_three_month_top10_pilot.py"
