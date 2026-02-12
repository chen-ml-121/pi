# source ./.venv/bin/activate

# XLA_PYTHON_CLIENT_MEM_FRACTION=0.9  python scripts/train.py  pi0_franka_suction --exp-name=pi0_franka_suction_0923 --overwrite

source /robby/share/robbyvla/zhihuan/miniconda3/etc/profile.d/conda.sh
conda activate openpi

# JAX 分布式环境变量（使用官方标准名称）
export JAX_PROCESS_COUNT=${NODE_SIZE}
export JAX_PROCESS_INDEX=${NODE_RANK}
export JAX_COORDINATOR_ADDRESS="${MASTER_IP}:${MASTER_PORT:-12345}"
export JAX_DISTRIBUTED_TIMEOUT=1200

export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export WANDB_MODE=offline
export USE_TF=0
export USE_TORCH=0
export USE_JAX=1

export NCCL_IB_DISABLE=0 
export NCCL_SOCKET_IFNAME=bond0
export NCCL_NET_GDR_LEVEL=2
export NCCL_TIMEOUT=3600
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN

ulimit -n 1000000

# 打印调试信息
echo "=== JAX 分布式配置 ==="
echo "JAX_NUM_PROCESSES: ${JAX_NUM_PROCESSES}"
echo "JAX_PROCESS_ID: ${JAX_PROCESS_ID}"
echo "JAX_COORDINATOR_ADDRESS: ${JAX_COORDINATOR_ADDRESS}"
echo "======================"

python /robby/share/robbyvla/zhihuan/code/openpi/scripts/train_multi_node.py \
  pi05_flexiv_multitask \
  --exp-name=test \
  --num_workers=16 \
  --batch_size=512 \
  --num_train_steps=31250 \
  --save_interval=1000 \
  --keep_period=5000 \
  --fsdp_devices=1 \
  --overwrite