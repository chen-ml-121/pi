export NCCL_P2P_DISABLE=1

export CUDA_VISIBLE_DEVICES=1,2

XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi0_qingloong_lora --exp-name=test --overwrite
