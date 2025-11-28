import dataclasses
import logging
import socket

import tyro

from openpi.policies.policy_lerobot import LeRobotDeployConfig, LeRobotPolicy
from openpi.serving import websocket_policy_server


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # LeRobot checkpoint 路径
    ckpt_path: str = "/home/zhihuan/lerobot/outputs/train/2025-11-26/23-27-15_jat/checkpoints/last/pretrained_model"
    
    # 设备
    device: str = "cuda"

    # Port to serve the policy on.
    port: int = 8000


def main(args: Args) -> None:
    # 创建 LeRobot 配置
    cfg = LeRobotDeployConfig(
        ckpt_path=args.ckpt_path,
        device=args.device
    )
    
    # 创建 LeRobot 策略
    policy = LeRobotPolicy(cfg)

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=None,  # LeRobot 策略不需要 metadata
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))