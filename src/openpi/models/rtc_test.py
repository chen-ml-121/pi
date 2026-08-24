import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import rtc


def test_prefix_weights_exp():
    weights = np.asarray(
        rtc.prefix_weights(
            jnp.asarray(3),
            execution_horizon=8,
            action_horizon=12,
            schedule=rtc.AttentionSchedule.EXP,
        )
    )
    np.testing.assert_array_equal(weights[:3], np.ones(3))
    assert np.all(np.diff(weights[3:8]) < 0)
    np.testing.assert_array_equal(weights[8:], np.zeros(4))


def test_guidance_moves_velocity_toward_previous_actions():
    x_t = jnp.zeros((1, 8, 2))
    previous = jnp.ones((1, 8, 2))
    config = rtc.RTCConfig(enabled=True, execution_horizon=6, max_guidance_weight=10.0)

    base = rtc.guided_velocity(
        x_t, jnp.asarray(0.5), lambda value: jnp.zeros_like(value), None, jnp.asarray(2), config
    )
    guided = rtc.guided_velocity(
        x_t, jnp.asarray(0.5), lambda value: jnp.zeros_like(value), previous, jnp.asarray(2), config
    )
    np.testing.assert_array_equal(np.asarray(base), np.zeros_like(np.asarray(base)))
    assert np.all(np.asarray(guided[:, :2]) < 0)
    np.testing.assert_array_equal(np.asarray(guided[:, 6:]), np.zeros((1, 2, 2)))


def test_guidance_jits_with_dynamic_delay():
    config = rtc.RTCConfig(enabled=True, execution_horizon=6)
    fn = jax.jit(
        lambda delay: rtc.guided_velocity(
            jnp.zeros((1, 8, 2)),
            jnp.asarray(0.5),
            lambda value: value,
            jnp.ones((1, 8, 2)),
            delay,
            config,
        )
    )
    assert fn(jnp.asarray(2)).shape == (1, 8, 2)


def test_config_is_a_static_jax_argument():
    fn = jax.jit(
        lambda config, delay: rtc.prefix_weights(
            delay, config.execution_horizon, 8, config.prefix_attention_schedule
        )
    )
    config = rtc.RTCConfig(enabled=True, execution_horizon=6)
    assert fn(config, jnp.asarray(2)).shape == (8,)
