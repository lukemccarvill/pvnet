#!/bin/bash
#SBATCH --job-name=pvnet-sat-top10-june
#SBATCH --partition=medium
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=pvnet-sat-top10-june-%j.out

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
"${PVNET_VENV}/bin/python" -u "$REPO_ROOT/Luke-ARC/data_prep/stage_satellite_june_top10.py"
