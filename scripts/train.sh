export NCCL_P2P_DISABLE=1

export CUDA_VISIBLE_DEVICES=2,3

XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi0_fetch_lora --exp-name=fetch_place_bowl_0328 --overwrite