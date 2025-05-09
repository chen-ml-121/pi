source ./.venv/bin/activate

export NCCL_P2P_DISABLE=1

export CUDA_VISIBLE_DEVICES=0,2

XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi0_fast_fetch --exp-name=pi0_fast_fetch_prepare_groceries_pick_bowl_0508 --overwrite