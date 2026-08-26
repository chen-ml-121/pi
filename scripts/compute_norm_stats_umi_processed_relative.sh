#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
CONDA_ROOT=${CONDA_ROOT:-/inspire/hdd/global_user/liuhairuo-253208120281/miniconda3}
source "$CONDA_ROOT/bin/activate" "${CONDA_ENV:-openpi}"
export HF_LEROBOT_HOME=${HF_LEROBOT_HOME:-/inspire/qb-ilm2/project/robot-body/liuhairuo-253208120281}
export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-/inspire/hdd/global_user/liuhairuo-253208120281/cache/openpi}
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$REPO_ROOT"
exec python scripts/compute_norm_stats_umi_processed_relative_fast.py "$@"
