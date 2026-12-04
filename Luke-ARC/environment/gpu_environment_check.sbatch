#!/bin/bash
#SBATCH --job-name=pvnet-envcheck
#SBATCH --partition=short
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --output=pvnet-envcheck-%j.out

set -euo pipefail

if [[ -z "${PVNET_VENV:-}" ]]; then
    echo "Set PVNET_VENV to the ARC virtual-environment directory before submitting." >&2
    exit 2
fi
if [[ ! -f "$PVNET_VENV/bin/activate" ]]; then
    echo "No virtual environment activation script at $PVNET_VENV/bin/activate" >&2
    exit 2
fi

source "$PVNET_VENV/bin/activate"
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
python "$REPO_ROOT/Luke-ARC/environment/check_environment.py"
