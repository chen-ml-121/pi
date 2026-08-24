import dataclasses
import enum

import jax
import jax.numpy as jnp


class AttentionSchedule(enum.StrEnum):
    ZEROS = "zeros"
    ONES = "ones"
    LINEAR = "linear"
    EXP = "exp"


@jax.tree_util.register_static
@dataclasses.dataclass(frozen=True)
class RTCConfig:
    enabled: bool = False
    execution_horizon: int = 10
    max_guidance_weight: float = 10.0
    prefix_attention_schedule: AttentionSchedule = AttentionSchedule.EXP

    def __post_init__(self) -> None:
        if self.execution_horizon <= 0:
            raise ValueError("RTC execution_horizon must be positive")
        if self.max_guidance_weight <= 0:
            raise ValueError("RTC max_guidance_weight must be positive")


def prefix_weights(inference_delay, execution_horizon: int, action_horizon: int, schedule: AttentionSchedule):
    """Construct RTC prefix weights without data-dependent array shapes."""
    delay = jnp.clip(jnp.asarray(inference_delay, dtype=jnp.int32), 0, execution_horizon)
    index = jnp.arange(action_horizon)
    if schedule == AttentionSchedule.ZEROS:
        return (index < delay).astype(jnp.float32)
    if schedule == AttentionSchedule.ONES:
        return (index < execution_horizon).astype(jnp.float32)

    denominator = jnp.maximum(execution_horizon - delay + 1, 1)
    linear = jnp.clip((execution_horizon - index) / denominator, 0.0, 1.0)
    weights = jnp.where(index < delay, 1.0, linear)
    weights = jnp.where(index >= execution_horizon, 0.0, weights)
    if schedule == AttentionSchedule.EXP:
        weights = weights * jnp.expm1(weights) / jnp.expm1(jnp.asarray(1.0))
    return weights.astype(jnp.float32)


def guided_velocity(x_t, time, denoise_fn, previous_actions, inference_delay, config: RTCConfig):
    """Apply RTC inpainting guidance to one flow-matching denoising step."""
    if previous_actions is None or not config.enabled:
        return denoise_fn(x_t)

    action_horizon = x_t.shape[-2]
    execution_horizon = min(config.execution_horizon, previous_actions.shape[-2], action_horizon)
    weights = prefix_weights(
        inference_delay, execution_horizon, action_horizon, config.prefix_attention_schedule
    )[None, :, None]

    padded_previous = jnp.zeros_like(x_t)
    previous_length = min(previous_actions.shape[-2], action_horizon)
    previous_dim = min(previous_actions.shape[-1], x_t.shape[-1])
    padded_previous = padded_previous.at[:, :previous_length, :previous_dim].set(
        previous_actions[:, :previous_length, :previous_dim]
    )

    def velocity_and_clean(value):
        velocity = denoise_fn(value)
        clean = value - time * velocity
        return velocity, clean

    (velocity, clean), pullback = jax.vjp(velocity_and_clean, x_t)
    error = jax.lax.stop_gradient((padded_previous - clean) * weights)
    correction = pullback((jnp.zeros_like(velocity), error))[0]

    tau = 1.0 - time
    one_minus_tau_sq = jnp.square(1.0 - tau)
    inv_r2 = (one_minus_tau_sq + jnp.square(tau)) / jnp.maximum(one_minus_tau_sq, 1e-8)
    coefficient = jnp.nan_to_num(
        (1.0 - tau) / jnp.maximum(tau, 1e-8), posinf=config.max_guidance_weight
    )
    guidance_weight = jnp.minimum(coefficient * inv_r2, config.max_guidance_weight)
    return velocity - guidance_weight * correction
