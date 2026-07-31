#!/usr/bin/env bash
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$REPO_ROOT"

CONDA_ROOT=${CONDA_ROOT:-/inspire/hdd/global_user/liuhairuo-253208120281/miniconda3}
CONDA_ENV=${CONDA_ENV:-openpi}
source "$CONDA_ROOT/bin/activate" "$CONDA_ENV"
PYTHON=${PYTHON:-$CONDA_PREFIX/bin/python}

set -euo pipefail

export WANDB_MODE=${WANDB_MODE:-offline}
export HF_LEROBOT_HOME=${HF_LEROBOT_HOME:-/inspire/qb-ilm2/project/robot-body/public/hairuoliu}
# Compute nodes have no internet; point openpi's asset cache at the pre-populated
# shared copy so maybe_download() finds gs:// assets (e.g. paligemma_tokenizer.model)
# locally instead of failing to reach storage.googleapis.com.
export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-/inspire/hdd/global_user/liuhairuo-253208120281/cache/openpi}

# KEY=value args set env vars (uppercase knobs consumed here); everything else is
# forwarded verbatim to train.py as extra tyro flags.
FORWARD_ARGS=()
for arg in "$@"; do
    if [[ "$arg" =~ ^[A-Za-z_][A-Za-z0-9_]*=.*$ ]]; then
        export "$arg"
        key=${arg%%=*}
        [[ "$key" =~ ^[A-Z_][A-Z0-9_]*$ ]] || FORWARD_ARGS+=("$arg")
    else
        FORWARD_ARGS+=("$arg")
    fi
done

CONFIG=${CONFIG:-pi05_franka_dual}
EXP_NAME=${EXP_NAME:-pi05_franka_dual_umi_arrange_the_fruits_0730}
BATCH_SIZE=${BATCH_SIZE:-16}
NUM_STEPS=${NUM_STEPS:-30000}
SAVE_INTERVAL=${SAVE_INTERVAL:-1000}
# fsdp_devices=1 -> data-parallel over all visible devices; set to the device
# count to fully shard the model within the JAX mesh.
FSDP_DEVICES=${FSDP_DEVICES:-1}

# --overwrite by default (matches the old single-GPU script); OVERWRITE=false to keep,
# RESUME=true to continue from the latest checkpoint.
RESUME=${RESUME:-false}
OVERWRITE=${OVERWRITE:-true}
RUN_FLAGS=()
[[ "$RESUME" == "true" ]] && RUN_FLAGS+=(--resume) || { [[ "$OVERWRITE" == "true" ]] && RUN_FLAGS+=(--overwrite); }

echo "PI05 franka_dual JAX training"
echo "  CONFIG=$CONFIG EXP_NAME=$EXP_NAME"
echo "  BATCH_SIZE=$BATCH_SIZE NUM_STEPS=$NUM_STEPS SAVE_INTERVAL=$SAVE_INTERVAL FSDP_DEVICES=$FSDP_DEVICES"
echo "  PYTHON=$PYTHON"
echo

"$PYTHON" scripts/train.py "$CONFIG" \
    --exp_name="$EXP_NAME" \
    --batch_size="$BATCH_SIZE" \
    --num_train_steps="$NUM_STEPS" \
    --save_interval="$SAVE_INTERVAL" \
    --fsdp_devices="$FSDP_DEVICES" \
    "${RUN_FLAGS[@]}" \
    "${FORWARD_ARGS[@]}"
