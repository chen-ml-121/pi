import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_flexiv_example() -> dict:
    """Creates a random input example for the flexiv policy."""
    return {
        "observation.state": np.random.rand(16).astype(np.float32),
        "observation.images.cam1": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation.images.cam2": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation.images.cam3": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "do something",
    }


def make_flexiv_example_with_effort() -> dict:
    """Creates a random input example for the flexiv policy with effort."""
    example = make_flexiv_example()
    example["observation.effort"] = np.random.rand(16).astype(np.float32)
    return example


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class FlexivInputs(transforms.DataTransformFn):
    """
    Flexiv 机械臂的输入转换。
    支持 3 个相机输入和可选的 effort 数据。
    """

    model_type: _model.ModelType = _model.ModelType.PI0

    def __call__(self, data: dict) -> dict:
        # 从 repack 后的格式读取
        base_image = _parse_image(data["images"]["cam_high"])
        wrist_image_1 = _parse_image(data["images"]["cam_left_wrist"])
        wrist_image_2 = _parse_image(data["images"]["cam_right_wrist"])

        inputs = {
            "state": data["state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image_1,
                "right_wrist_0_rgb": wrist_image_2,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
        }

        # 处理 effort 数据
        if "effort" in data:
            inputs["effort"] = data["effort"]

        # Actions 只在训练时存在
        if "actions" in data:
            inputs["actions"] = data["actions"]

        # Prompt
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class FlexivOutputs(transforms.DataTransformFn):
    """
    Flexiv 机械臂的输出转换。
    Flexiv 双臂: 16 维 actions (每臂 7 dofs + 1 gripper)
    """
    
    action_dim: int = 16

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :self.action_dim])}