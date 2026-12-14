#!/bin/bash
#SBATCH --job-name=pvnet-ukv-all-gsp
#SBATCH --partition=medium
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=pvnet-ukv-all-gsp-%j.out

set -euo pipefail

if [[ -z "${PVNET_DATA_ROOT:-}" ]]; then
    echo "Set PVNET_DATA_ROOT to the persistent ARC data directory before submission." >&2
    exit 2
fi
if [[ -z "${PVNET_VENV:-}" || ! -x "${PVNET_VENV}/bin/python" ]]; then
    echo "Set PVNET_VENV to the prepared PVNet virtual environment before submission." >&2
    exit 2
fi
if [[ -z "${CEDA_TOKEN:-}" ]]; then
    echo "CEDA_TOKEN was not passed to this job. See Luke-ARC/README.md for secure token handling." >&2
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
"${PVNET_VENV}/bin/python" -u "$REPO_ROOT/Luke-ARC/data_prep/prepare_ukv_all_gsps.py"
