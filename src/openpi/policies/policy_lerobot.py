import logging
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Union, TypeAlias

import numpy as np
import torch

from openpi_client import base_policy as _base_policy

BasePolicy: TypeAlias = _base_policy.BasePolicy

from lerobot.policies.jat.modeling_jat import JatPolicy
from lerobot.policies.factory import make_pre_post_processors


# ==========================
# 配置
# ==========================
@dataclass
class LeRobotDeployConfig:
    """LeRobot 部署配置。"""
    # checkpoint 根目录
    ckpt_path: Union[str, Path]
    # 推理设备
    device: str = "cuda"


# ==========================
# 加载 LeRobot 模型和处理器
# ==========================
def load_lerobot_model_and_processors(cfg: LeRobotDeployConfig):
    """
    加载 LeRobot 模型及其对应的预处理器和后处理器。
    """
    ckpt_path = Path(cfg.ckpt_path)
    device = torch.device(cfg.device)

    policy = JatPolicy.from_pretrained(ckpt_path)
    policy.to(device)
    policy.eval()
    config = policy.config

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=ckpt_path,
    )

    return policy, preprocessor, postprocessor, device


# ==========================
# 封装成 OpenPI Policy
# ==========================
class LeRobotPolicy(BasePolicy):
    """
    集成了 LeRobot 标准预处理和后处理的 Policy。
    """

    def __init__(self, cfg: LeRobotDeployConfig):
        self.cfg = cfg
        (
            self.model,
            self.preprocessor,
            self.postprocessor,
            self.device,
        ) = load_lerobot_model_and_processors(cfg)

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """
        使用 LeRobot 模型进行一次前向推理。

        参数
        ----
        obs : Dict[str, Any]
            来自 OpenPI server 的 observation。

        返回
        ----
        Dict[str, Any]
            形如 {\"actions\": np.ndarray 或 PolicyAction}。
        """
        try:
            # 1. LeRobot 预处理（归一化等）
            for key in obs:
                if isinstance(obs[key], np.ndarray):
                    obs[key] = torch.from_numpy(obs[key]).to(self.device, dtype=torch.float32)
            processed_obs = self.preprocessor(obs)

            # 2. 前向推理
            with torch.no_grad():
                action = self.model.select_action(processed_obs)

            # 3. 后处理（反归一化、迁回 CPU、打包成 PolicyAction 等）
            action = self.postprocessor(action).numpy()

            return {"actions": action}

        except Exception:
            logging.error(traceback.format_exc())
            logging.warning(
                "LeRobotPolicy.infer 出错，请检查 obs 格式"
            )
            return {"actions": "error"}

    def reset(self) -> None:
        """
        重置内部模型状态
        """
        self.model.reset()