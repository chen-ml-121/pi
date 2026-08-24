import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_franka_dual_example() -> dict:
    """Creates a random input example for the dual-arm franka policy.

    Dual-arm (bimanual) franka with a three-camera setup:
    - cam1: middle / third-person (zed) view  # disabled: training without the middle view
    - cam2: left wrist camera
    - cam3: right wrist camera
    State/action are 16-dim: [left_arm(7) + left_gripper(1), right_arm(7) + right_gripper(1)].
    """
    return {
        "observation.state": np.random.rand(16),
        # cam1 (middle / third-person view) enabled for three-camera training.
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
class FrankaDualInputs(transforms.DataTransformFn):
    """
    Converts inputs to the model to the expected format. Used for both training and inference.

    The dual-arm franka three-camera setup maps its three cameras onto the three image
    slots that Pi0 supports: one third-person view (base) and two wrist views (left/right).
    """

    # Determines which model will be used.
    # Do not change this for your own dataset.
    model_type: _model.ModelType
    include_base_camera: bool = True

    def __call__(self, data: dict) -> dict:
        # Possibly need to parse images to uint8 (H,W,C) since LeRobot automatically
        # stores as float32 (C,H,W), gets skipped for policy inference.
        # cam1 -> base (third-person), cam2 -> left wrist, cam3 -> right wrist.
        # cam1 (middle / third-person zed) is enabled for three-camera training.
        wrist_image_1 = _parse_image(data["observation.images.cam2"])
        wrist_image_2 = _parse_image(data["observation.images.cam3"])
        if self.include_base_camera:
            base_image = _parse_image(data["observation.images.cam1"])
        else:
            # Pi0 has a fixed three-slot image interface.  UMI provides only the
            # two wrist views, so preserve the base slot shape but mask every
            # token from it out of attention.
            base_image = np.zeros_like(wrist_image_1)

        # The model always expects a base_0_rgb slot (see model.IMAGE_KEYS), so we keep the
        # slot but feed a zero image and mask it out (np.False_) instead of removing it.

        # Create inputs dict. Do not change the keys in the dict below.
        inputs = {
            "state": data["observation.state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image_1,
                "right_wrist_0_rgb": wrist_image_2,
            },
            "image_mask": {
                "base_0_rgb": np.bool_(self.include_base_camera),
                "left_wrist_0_rgb": np.True_,
                # Both wrist cameras are real images for the dual-arm franka setup.
                "right_wrist_0_rgb": np.True_,
            },
        }

        # Pad actions to the model action dimension. Keep this for your own dataset.
        # Actions are only available during training.
        if "actions" in data:
            inputs["actions"] = data["actions"]

        # Pass the prompt (aka language instruction) to the model.
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class FrankaDualOutputs(transforms.DataTransformFn):
    """
    Converts outputs from the model back to the dataset specific format. Used for inference only.
    """

    def __call__(self, data: dict) -> dict:
        # Only return the first 16 actions -- the dual-arm franka action dimension
        # ([left_arm(7)+left_gripper(1), right_arm(7)+right_gripper(1)]). The rest is padding.
        return {"actions": np.asarray(data["actions"][:, :16])}
