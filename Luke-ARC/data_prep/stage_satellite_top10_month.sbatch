#!/bin/bash
#SBATCH --job-name=pvnet-sat-top10
#SBATCH --partition=medium
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=pvnet-sat-top10-%j.out

set -euo pipefail

if [[ -z "${PVNET_DATA_ROOT:-}" ]]; then
    echo "Set PVNET_DATA_ROOT before submitting (for example: export PVNET_DATA_ROOT=\"\$DATA/pvnet\")." >&2
    exit 2
fi
if [[ -z "${PVNET_VENV:-}" || ! -x "${PVNET_VENV}/bin/python" ]]; then
    echo "Set PVNET_VENV to the prepared PVNet virtual environment before submitting." >&2
    exit 2
fi
if [[ -z "${SATELLITE_MONTH:-}" || ! "${SATELLITE_MONTH}" =~ ^[0-9]{4}-[0-9]{2}$ ]]; then
    echo "Set SATELLITE_MONTH as YYYY-MM (for example: 2020-07)." >&2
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
"${PVNET_VENV}/bin/python" \
    "$REPO_ROOT/Luke-ARC/data_prep/stage_satellite_top10_month.py" \
    --month "$SATELLITE_MONTH"
