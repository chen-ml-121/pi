#!/bin/bash

# source ./.venv/bin/activate

# XLA_PYTHON_CLIENT_MEM_FRACTION=0.9  python scripts/train.py  pi0_franka_suction --exp-name=pi0_franka_suction_0923 --overwrite

source /inspire/hdd/global_user/liuhairuo-253208120281/miniconda3/bin/activate
conda activate openpi

NNODES=${PET_NNODES:-1}
NODE_RANK=${PET_NODE_RANK:-0}
MASTER_ADDR=${PET_MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${PET_MASTER_PORT:-23456}
NPROC_PER_NODE=${PET_NPROC_PER_NODE:-8}

# JAX 分布式环境变量
export JAX_PROCESS_COUNT=${NNODES}
export JAX_PROCESS_INDEX=${NODE_RANK}
export JAX_COORDINATOR_ADDRESS=${MASTER_ADDR}:${MASTER_PORT}
export JAX_DISTRIBUTED_TIMEOUT=1200

# XLA 和框架配置
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export WANDB_MODE=offline
export USE_TF=0
export USE_TORCH=0
export USE_JAX=1

# NCCL 配置
export NCCL_IB_DISABLE=0 
export NCCL_SOCKET_IFNAME=bond0
export NCCL_NET_GDR_LEVEL=2
export NCCL_TIMEOUT=3600
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN
export NCCL_IB_HCA=mlx5
export NCCL_IB_GID_INDEX=3

ulimit -n 1000000

# 打印最终配置
echo "=== JAX 分布式最终配置 ==="
echo "NNODES: ${NNODES}"
echo "NODE_RANK: ${NODE_RANK}"
echo "NPROC_PER_NODE: ${NPROC_PER_NODE}"
echo "MASTER_ADDR: ${MASTER_ADDR}"
echo "MASTER_PORT: ${MASTER_PORT}"
echo "JAX_PROCESS_COUNT: ${JAX_PROCESS_COUNT}"
echo "JAX_PROCESS_INDEX: ${JAX_PROCESS_INDEX}"
echo "JAX_COORDINATOR_ADDRESS: ${JAX_COORDINATOR_ADDRESS}"
echo "HOSTNAME: $(hostname)"
echo "=========================="

export HF_LEROBOT_HOME=/inspire/hdd/global_user/liuhairuo-253208120281/cache/huggingface/lerobot
export CACHE_ROOT=/inspire/hdd/global_user/liuhairuo-253208120281/cache
export WANDB_DIR=${CACHE_ROOT}/wandb/${NODE_ID}
export OPENPI_DATA_HOME=${CACHE_ROOT}/openpi

which python

# 运行训练
python /inspire/hdd/global_user/liuhairuo-253208120281/pi0_maniskill_qinglong_flexiv/scripts/train_multi_node.py \
  pi05_flexiv_multitask \
  --exp-name=test \
  --num_workers=1 \
  --batch_size=32 \
  --num_train_steps=10 \
  --save_interval=1000 \
  --keep_period=5000 \
  --fsdp_devices=1 \
  --overwrite