source ./.venv/bin/activate

XLA_PYTHON_CLIENT_MEM_FRACTION=0.9  python scripts/train.py  pi05_flexiv --exp-name=pi05_flexiv --overwrite