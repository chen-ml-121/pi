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

# ---- multi-node ----------------------------------------------------------------
# JAX runs one process per *node* (not per GPU), and that process owns all of the
# node's GPUs -- so this script is launched once per node, unlike torchrun. The
# launcher's PET_* variables provide the topology; NNODES/NODE_RANK/MASTER_* can be
# set by hand to override (e.g. NNODES=2 NODE_RANK=1 MASTER_ADDR=<node0>).
NNODES=${NNODES:-${PET_NNODES:-1}}
NODE_RANK=${NODE_RANK:-${PET_NODE_RANK:-0}}
MASTER_ADDR=${MASTER_ADDR:-${PET_MASTER_ADDR:-127.0.0.1}}
MASTER_PORT=${MASTER_PORT:-${PET_MASTER_PORT:-23456}}

# train.py reads these; with JAX_PROCESS_COUNT=1 it stays a plain single-host run.
export JAX_PROCESS_COUNT=${NNODES}
export JAX_PROCESS_INDEX=${NODE_RANK}
export JAX_COORDINATOR_ADDRESS=${MASTER_ADDR}:${MASTER_PORT}
# Model init and the first dataset scan can easily exceed the 300s default before the
# hosts meet at the first barrier.
export JAX_DISTRIBUTED_TIMEOUT=${JAX_DISTRIBUTED_TIMEOUT:-1200}

export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export NCCL_ASYNC_ERROR_HANDLING=${NCCL_ASYNC_ERROR_HANDLING:-1}
# If cross-node collectives hang or fall back to TCP, pin the fabric explicitly, e.g.
#   NCCL_SOCKET_IFNAME=bond0 NCCL_IB_DISABLE=0 NCCL_NET_GDR_LEVEL=2

# Many dataloader workers x many open video shards; raise the fd limit as far as the
# hard limit allows (best effort -- not permitted in every container).
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true

# A crashing JAX process dumps a core as large as its memory footprint (20-30 GB each),
# and a multi-node failure crashes every node at once -- that fills the shared
# filesystem fast. Set CORE_LIMIT=unlimited to keep cores for debugging.
ulimit -c "${CORE_LIMIT:-0}" 2>/dev/null || true

# --overwrite by default (matches the old single-GPU script); OVERWRITE=false to keep,
# RESUME=true to continue from the latest checkpoint.
RESUME=${RESUME:-false}
OVERWRITE=${OVERWRITE:-true}
RUN_FLAGS=()
[[ "$RESUME" == "true" ]] && RUN_FLAGS+=(--resume) || { [[ "$OVERWRITE" == "true" ]] && RUN_FLAGS+=(--overwrite); }

echo "PI05 franka_dual JAX training"
echo "  CONFIG=$CONFIG EXP_NAME=$EXP_NAME"
echo "  BATCH_SIZE=$BATCH_SIZE NUM_STEPS=$NUM_STEPS SAVE_INTERVAL=$SAVE_INTERVAL FSDP_DEVICES=$FSDP_DEVICES"
echo "  NNODES=$NNODES NODE_RANK=$NODE_RANK COORDINATOR=$JAX_COORDINATOR_ADDRESS HOST=$(hostname)"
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
