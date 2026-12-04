#!/bin/bash
#SBATCH --job-name=pvnet-top10-coverage
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=pvnet-top10-coverage-%j.out

set -euo pipefail
if [[ -z "${PVNET_DATA_ROOT:-}" || -z "${PVNET_VENV:-}" || ! -x "${PVNET_VENV}/bin/python" ]]; then
    echo "Set PVNET_DATA_ROOT and PVNET_VENV before submitting." >&2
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
"${PVNET_VENV}/bin/python" -u "$REPO_ROOT/Luke-ARC/validation/check_june_2020_top10_coverage.py"
