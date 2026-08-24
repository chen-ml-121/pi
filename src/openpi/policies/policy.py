from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.models import rtc as _rtc
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
        rtc_config: _rtc.RTCConfig | None = None,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device
        self._rtc_config = rtc_config
        if rtc_config is not None and rtc_config.enabled:
            self._metadata = {
                **self._metadata,
                "rtc": {
                    "enabled": True,
                    "execution_horizon": rtc_config.execution_horizon,
                    "max_guidance_weight": rtc_config.max_guidance_weight,
                    "prefix_attention_schedule": rtc_config.prefix_attention_schedule.value,
                    "action_horizon": model.action_horizon,
                },
            }

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        rtc_request = inputs.pop("_rtc", None)
        if rtc_request is not None:
            if self._is_pytorch_model:
                raise NotImplementedError("RTC is currently implemented for JAX policies only")
            if self._rtc_config is None or not self._rtc_config.enabled:
                raise ValueError("This policy server was not started with RTC enabled")
            previous_actions = rtc_request.get("previous_actions")
            if previous_actions is not None:
                previous_actions = np.asarray(previous_actions)
                if previous_actions.ndim != 2:
                    raise ValueError("_rtc.previous_actions must have shape (time, action_dim)")
                # Normalize and pad old actions through the exact same transforms
                # used during training before applying RTC guidance.
                inputs["actions"] = previous_actions
        inputs = self._input_transform(inputs)
        normalized_previous_actions = inputs.pop("actions", None) if rtc_request is not None else None
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if rtc_request is not None:
            inference_delay = int(rtc_request["inference_delay"])
            if not 0 <= inference_delay <= self._rtc_config.execution_horizon:
                raise ValueError(
                    f"RTC inference_delay must be between 0 and {self._rtc_config.execution_horizon}, "
                    f"got {inference_delay}"
                )
            if self._rtc_config.execution_horizon > self._model.action_horizon - inference_delay:
                raise ValueError(
                    "RTC requires execution_horizon <= action_horizon - inference_delay; "
                    f"got {self._rtc_config.execution_horizon} > "
                    f"{self._model.action_horizon - inference_delay}"
                )
            sample_kwargs.update(
                previous_actions=(
                    None
                    if normalized_previous_actions is None
                    else jnp.asarray(normalized_previous_actions)[None, ...]
                ),
                inference_delay=jnp.asarray(inference_delay, dtype=jnp.int32),
                rtc_config=self._rtc_config,
            )
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        if rtc_request is not None:
            outputs["rtc"] = {
                "enabled": True,
                "inference_delay": inference_delay,
                "execution_horizon": self._rtc_config.execution_horizon,
            }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
