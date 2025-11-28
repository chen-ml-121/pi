import logging
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Union, TypeAlias

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from openpi_client import base_policy as _base_policy

BasePolicy: TypeAlias = _base_policy.BasePolicy

from lerobot.policies.jat.modeling_jat import JatPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.processor import PolicyAction


# ==========================
# rpy <-> quaternion 工具
# ==========================
def quaternion_to_euler(quat: np.ndarray) -> np.ndarray:
    """
    Quaternion (w, x, y, z) → Euler (roll, pitch, yaw)，单位：弧度。
    """
    assert quat.shape[-1] == 4
    # scipy 顺序是 [x, y, z, w]
    r = R.from_quat([quat[1], quat[2], quat[3], quat[0]])
    euler = r.as_euler("xyz", degrees=False)
    return euler


def euler_to_quaternion(euler: np.ndarray, seq: str = "xyz", degrees: bool = False) -> np.ndarray:
    """
    Euler (roll, pitch, yaw) → Quaternion (w, x, y, z)，单位：弧度。
    """
    assert euler.shape[-1] == 3
    quat = R.from_euler(seq, euler, degrees=degrees).as_quat()
    # scipy returns [x, y, z, w], convert to [w, x, y, z]
    return quat[..., [3, 0, 1, 2]]


# ==========================
# 配置
# ==========================
@dataclass
class LeRobotDeployConfig:
    # checkpoint 根目录
    ckpt_path: Union[str, Path]
    # 设备
    device: str = "cuda"


# ==========================
# 单相机 + rpy 工具：编码 obs
# ==========================
def encode_obs_single_cam_with_rpy(observation: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """
    将环境的 observation 编码成 LeRobot policy 接受的 obs。
    假设：
      - 单相机 RGB 图像在 observation["observation/image"]，shape: [H, W, 3]
      - 机器人状态 observation["observation/state"]:
            [x, y, z, qw, qx, qy, qz, ...extra...]

    输出：
      {
        "observation.images.cam1": [1, 3, H, W] float32,
        "observation.state":       [1, state_dim] float32 (x,y,z,roll,pitch,yaw,extra...)
      }
    """

    # ======================
    # 1. 处理相机图像
    # ======================
    img = observation["observation/image"]  # H x W x 3

    # 如果原始是 BGR，这里转成 RGB；若已是 RGB 可以注释掉
    if img.shape[-1] == 3:
        img = img[..., [2, 1, 0]]  # BGR -> RGB

    img = img.astype(np.float32)
    img = np.expand_dims(np.moveaxis(img, -1, 0), axis=0)  # [1, 3, H, W]
    img_tensor = torch.tensor(img, dtype=torch.float32)

    # ======================
    # 2. 处理状态 + rpy
    # ======================
    state = np.array(observation["observation/state"], dtype=np.float32)

    pos = state[0:3]         # x, y, z
    quat = state[3:7]        # qw, qx, qy, qz
    extra = state[7:]        # 其余自由度，例如 gripper width 等

    rpy = quaternion_to_euler(quat)  # roll, pitch, yaw

    # 拼成: [x, y, z, roll, pitch, yaw, extra...]
    rpy_state = np.concatenate([pos, rpy, extra], axis=0)
    rpy_state = np.expand_dims(rpy_state, axis=0)  # [1, state_dim]

    state_tensor = torch.tensor(rpy_state, dtype=torch.float32)

    return {
        "observation.images.cam1": img_tensor,
        "observation.state": state_tensor,
    }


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
        self.model, self.preprocessor, self.postprocessor, self.device = load_lerobot_model_and_processors(cfg)

    def _prepare_obs_for_preprocessor(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError(
            "_prepare_obs_for_preprocessor 已被 encode_obs_single_cam_with_rpy 取代，请直接调用 encode_obs_single_cam_with_rpy。"
        )

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """
        obs: OpenPI server 传进来的 observation。
        返回: {"actions": np.ndarray}，其中动作的旋转部分已从 rpy 转回四元数。
        """
        try:
            # 1. obs 编码，包含四元数 -> rpy
            raw_obs_for_lerobot = encode_obs_single_cam_with_rpy(obs)

            # 2. LeRobot 预处理（归一化、设备迁移等）
            processed_obs = self.preprocessor(raw_obs_for_lerobot)

            # 3. 前向推理
            with torch.no_grad():
                action = self.model.select_action(processed_obs)

            # 4. 后处理（反归一化、转回 CPU 等）
            action: PolicyAction = self.postprocessor(action)

            # 5. 提取动作 tensor
            if action.is_cuda:
                action = action.cpu()
            action_np = action.numpy()

            # 通常 B=1，先去掉 batch 维
            if action_np.ndim == 2 and action_np.shape[0] == 1:
                action_np = action_np.squeeze(0)  # (action_dim,)

            # ============= 在这里把 rpy -> quat =============
            # 假设动作结构: [x, y, z, roll, pitch, yaw, extra...]
            assert action_np.shape[0] >= 6, "action 维度至少要包含 [x,y,z,roll,pitch,yaw] 6 个元素"

            pos = action_np[0:3]          # x, y, z
            rpy = action_np[3:6]          # roll, pitch, yaw
            extra = action_np[6:]         # 其他维度（例如 gripper）

            quat = euler_to_quaternion(rpy)   # (w, x, y, z)

            # 重新拼接为 [x, y, z, qw, qx, qy, qz, extra...]
            action_with_quat = np.concatenate([pos, quat, extra], axis=0)

            # OpenPI 一般期望 (1, action_dim)
            action_chunk = np.expand_dims(action_with_quat, axis=0)  # (1, action_dim)

            return {"actions": action_chunk}

        except Exception:
            logging.error(traceback.format_exc())
            logging.warning(
                "LeRobotPolicy.infer 出错，请检查 obs 格式、encode_obs_single_cam_with_rpy "
                "以及 rpy->quaternion 的 action 结构假设是否正确。"
            )
            return {"actions": "error"}

    def reset(self) -> None:
        if hasattr(self.model, "reset"):
            self.model.reset()