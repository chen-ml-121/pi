import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


FLEXIV_GRIPPER_MAX = 0.085


def make_flexiv_example() -> dict:
    """Creates a random input example for the flexiv policy."""
    return {
        "observation.state": np.random.rand(16),
        "observation.images.cam1": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation.images.cam2": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation.images.cam3": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "do something",
    }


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
    This class is used to convert inputs to the model to the expected format. It is used for both training and inference.

    For your own dataset, you can copy this class and modify the keys based on the comments below to pipe
    the correct elements of your dataset into the model.
    """

    # Determines which model will be used.
    # Do not change this for your own dataset.
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        # Possibly need to parse images to uint8 (H,W,C) since LeRobot automatically
        # stores as float32 (C,H,W), gets skipped for policy inference.
        # Keep this for your own dataset, but if your dataset stores the images
        # in a different key than "observation/image" or "observation/wrist_image",
        # you should change it below.
        # Pi0 models support three image inputs at the moment: one third-person view,
        # and two wrist views (left and right). If your dataset does not have a particular type
        # of image, e.g. wrist images, you can comment it out here and replace it with zeros like we do for the
        # right wrist image below.
        base_image = _parse_image(data["observation.images.cam1"])
        wrist_image_1 = _parse_image(data["observation.images.cam2"])
        wrist_image_2 = _parse_image(data["observation.images.cam3"])

        # Create inputs dict. Do not change the keys in the dict below.
        inputs = {
            "state": data["observation.state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image_1,
                # Pad any non-existent images with zero-arrays of the appropriate shape.
                "right_wrist_0_rgb": wrist_image_2,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                # We only mask padding images for pi0 model, not pi0-FAST. Do not change this for your own dataset.
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }

        actions = np.asarray(data["actions"]).copy()
        actions[:, [7, 15]] /= FLEXIV_GRIPPER_MAX
        inputs["actions"] = actions

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class FlexivOutputs(transforms.DataTransformFn):
    """
    This class is used to convert outputs from the model back the the dataset specific format. It is
    used for inference only.

    For your own dataset, you can copy this class and modify the action dimension based on the comments below.
    """

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"][:, :16]).copy()

        # 反归一化夹爪
        actions[:, 7] = actions[:, 7] * FLEXIV_GRIPPER_MAX
        actions[:, 15] = actions[:, 15] * FLEXIV_GRIPPER_MAX

        return {"actions": actions}