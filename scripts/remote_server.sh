source ./.venv/bin/activate

export CUDA_VISIBLE_DEVICES=2

uv run scripts/serve_policy.py --port 9000 policy:checkpoint --policy.config=pi0_fast_fetch --policy.dir=/home/hairuo/VLA/checkpoints/pi0_fast_fetch/pi0_fast_fetch_prepare_groceries_pick_bowl_0512/29999