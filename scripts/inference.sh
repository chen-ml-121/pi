source ./.venv/bin/activate

export CUDA_VISIBLE_DEVICES=1

uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi0_fetch_lora --policy.dir=/data/model/hairuo_pi0/pi0_fetch_lora/fetch_pick_bowl_0411/49999/