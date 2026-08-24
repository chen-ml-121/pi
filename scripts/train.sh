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
export HF_LEROBOT_HOME=${HF_LEROBOT_HOME:-/inspire/qb-ilm2/project/robot-body/liuhairuo-253208120281}
# Compute nodes have no internet; point openpi's asset cache at the pre-populated
# shared copy so maybe_download() finds gs:// assets (e.g. paligemma_tokenizer.model)
# locally instead of failing to reach storage.googleapis.com.
export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-/inspire/hdd/global_user/liuhairuo-253208120281/cache/openpi}
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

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

CONFIG=${CONFIG:-pi05_franka_dual_lora}
EXP_NAME=${EXP_NAME:-pi05_franka_dual_lora_8.20}
BATCH_SIZE=${BATCH_SIZE:-16}
NUM_STEPS=${NUM_STEPS:-60000}
SAVE_INTERVAL=${SAVE_INTERVAL:-1000}
# fsdp_devices=1 -> data-parallel over all visible devices; set to the device
# count to fully shard the model within the JAX mesh.
FSDP_DEVICES=${FSDP_DEVICES:-1}

# These containers expose cross-node traffic through eth0 but also ship an
# RDMA NCCL plugin without a usable RDMA device. Pin multi-host collectives to
# the platform TCP network unless the launcher explicitly overrides it.
if [[ "${JAX_PROCESS_COUNT:-1}" -gt 1 ]]; then
    export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
    export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}
    # These containers expose a CXI/RDMA NCCL plugin even though the two pods do
    # not share a usable RDMA fabric. Force TCP sockets or clique initialization
    # can deadlock before step 0.
    export NCCL_NET=${NCCL_NET:-Socket}
    # JAX 0.5.3's communicator-splitting path deadlocks while concurrently
    # initializing the four cross-host GPU cliques.  Keep NCCL's supported
    # blocking semantics and disable that XLA resource-sharing optimization.
    export NCCL_COMM_BLOCKING=${NCCL_COMM_BLOCKING:-1}
    export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_enable_nccl_comm_splitting=false"
    # Keep fast intra-node transports enabled; only inter-node RDMA is disabled.
    export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-0}
    export NCCL_SHM_DISABLE=${NCCL_SHM_DISABLE:-0}
fi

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
if [[ "${JAX_PROCESS_COUNT:-1}" -gt 1 ]]; then
    echo "  JAX_PROCESS_ID=${JAX_PROCESS_ID:?} / JAX_PROCESS_COUNT=$JAX_PROCESS_COUNT"
    echo "  JAX_COORDINATOR_ADDRESS=${JAX_COORDINATOR_ADDRESS:?}"
    echo "  NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME NCCL_IB_DISABLE=$NCCL_IB_DISABLE"
    echo "  NCCL_NET=$NCCL_NET"
    echo "  NCCL_COMM_BLOCKING=$NCCL_COMM_BLOCKING"
    echo "  XLA_FLAGS=$XLA_FLAGS"
    echo "  NCCL_P2P_DISABLE=$NCCL_P2P_DISABLE NCCL_SHM_DISABLE=$NCCL_SHM_DISABLE"
fi
echo

"$PYTHON" scripts/train.py "$CONFIG" \
    --exp_name="$EXP_NAME" \
    --batch_size="$BATCH_SIZE" \
    --num_train_steps="$NUM_STEPS" \
    --save_interval="$SAVE_INTERVAL" \
    --fsdp_devices="$FSDP_DEVICES" \
    "${RUN_FLAGS[@]}" \
    "${FORWARD_ARGS[@]}"
