import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_stellar_example() -> dict:
    """Creates a random input example for the STELLAR handheld-gripper policy.

    Single-arm FastUMI rig with a single camera:
    - cam1: the handheld gripper's wrist camera (256x256, fisheye, no undistortion)
    State/action are 8-dim: xyz(3, metres, relative to each episode's frame 0) + quaternion wxyz(4) + gripper(1, raw clamp opening in mm over roughly 20..89).
    """
    return {
        "observation.state": np.random.rand(8),
        "observation.images.cam1": np.random.randint(256, size=(256, 256, 3), dtype=np.uint8),
        "prompt": "stacked squares of the same color",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class StellarInputs(transforms.DataTransformFn):
    """
    Converts inputs to the model to the expected format. Used for both training and inference.

    The rig ships a single wrist camera, which goes into the ``left_wrist_0_rgb`` slot to match what the image actually is.
    The base (third-person) and right wrist slots are zero-padded and masked out, the same way ``FrankaDualDataConfig`` drops its unused base view.
    """

    # Determines which model will be used.
    # Do not change this for your own dataset.
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        # Possibly need to parse images to uint8 (H,W,C) since LeRobot automatically stores as float32 (C,H,W), gets skipped for policy inference.
        wrist_image = _parse_image(data["observation.images.cam1"])

        # Create inputs dict. Do not change the keys in the dict below.
        inputs = {
            "state": data["observation.state"],
            "image": {
                # Pad the non-existent base and right wrist views with zero-arrays of the appropriate shape.
                "base_0_rgb": np.zeros_like(wrist_image),
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": np.zeros_like(wrist_image),
            },
            "image_mask": {
                # We only mask padding images for pi0 model, not pi0-FAST. Do not change this for your own dataset.
                "base_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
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
class StellarOutputs(transforms.DataTransformFn):
    """
    Converts outputs from the model back to the dataset specific format. Used for inference only.
    """

    def __call__(self, data: dict) -> dict:
        # Only return the first 8 actions -- the single-arm EEF action dimension (xyz(3) + quaternion wxyz(4) + gripper(1)).
        # The rest is padding.
        return {"actions": np.asarray(data["actions"][:, :8])}
