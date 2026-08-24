#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CONDA_ROOT=${CONDA_ROOT:-/inspire/hdd/global_user/liuhairuo-253208120281/miniconda3}
source "$CONDA_ROOT/bin/activate" "${CONDA_ENV:-openpi}"
EXP_NAME=${EXP_NAME:-pi05_franka_dual_gello_lora_8.20_bs32_8gpu}
LOGDIR=${LOGDIR:-$REPO_ROOT/checkpoints/pi05_franka_dual_gello_lora/$EXP_NAME/tensorboard}
PORT=${PORT:-6006}
echo "TensorBoard Gello: $LOGDIR"
exec tensorboard --logdir "$LOGDIR" --bind_all --port "$PORT"
