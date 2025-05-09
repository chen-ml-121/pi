source ./.venv/bin/activate

export CUDA_VISIBLE_DEVICES=1

uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi0_fetch_lora --policy.dir=/home/hairuo/VLA/checkpoints/pi0_fetch_lora/pi0_fetch_lora_prepare_groceries_pick_bowl_0508/29999