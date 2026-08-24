#!/usr/bin/env bash
set -euo pipefail

[[ $# -ge 1 ]] || { echo "Usage: $0 CHECKPOINT_DIR [serve_policy args...]" >&2; exit 2; }
CHECKPOINT_DIR=$1
shift
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
PYTHON=${PYTHON:-/inspire/hdd/global_user/liuhairuo-253208120281/miniconda3/envs/openpi/bin/python}
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$REPO_ROOT"
exec "$PYTHON" scripts/serve_policy.py \
  --port=8000 \
  --default-prompt="data collection" \
  --rtc \
  --rtc-execution-horizon=10 \
  --rtc-max-guidance-weight=10 \
  --rtc-schedule=EXP \
  policy:checkpoint \
  --policy.config=pi05_franka_dual_umi_lora \
  --policy.dir="$CHECKPOINT_DIR" \
  "$@"
