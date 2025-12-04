cd pi0_maniskill_qinglong_flexiv/

source ./.venv/bin/activate

CUDA_VISIBLE_DEVICES=1 python /home/zhihuan/pi0_maniskill_qinglong_flexiv/scripts/serve_policy_lerobot.py --ckpt_path /home/zhihuan/lerobot/outputs/train/2025-12-02/06-53-09_jat/checkpoints/020000/pretrained_model --port 8005