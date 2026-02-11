source ./.venv/bin/activate

XLA_PYTHON_CLIENT_MEM_FRACTION=0.9  python scripts/train.py  pi0_franka_suction --exp-name=pi0_franka_suction_0923 --overwrite
