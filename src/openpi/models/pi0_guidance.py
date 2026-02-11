import dataclasses
import logging
from typing import Tuple

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma as _gemma
import openpi.models.limoe_simple as _limoe
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

logger = logging.getLogger("openpi")

# Type aliases for better readability
Tokens = at.Float[at.Array, "b s emb"]
Mask = at.Bool[at.Array, "b s"]
ARMask = at.Bool[at.Array, " s"]


def make_attn_mask(input_mask: Mask, mask_ar: ARMask) -> at.Bool[at.Array, "b s s"]:
    """Create attention mask from input mask and autoregressive mask."""
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"],
    embedding_dim: int,
    min_period: float = 4e-3,
    max_period: float = 4.0,
) -> at.Float[at.Array, "b {embedding_dim}"]:
    """Compute sine-cosine positional embeddings for scalar positions."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij", pos, 2 * jnp.pi / period,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


@dataclasses.dataclass(frozen=True)
class Pi0_GuidanceConfig(_model.BaseModelConfig):
    """Configuration for Pi0 Guidance model."""
    
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"
    
    # Model-specific defaults
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = 48
    
    # Force input dimension
    force_dim: int = 6
    
    # LIMoE configuration
    num_experts: int = 4
    num_top_k: int = 1

    @property
    @override
    def model_type(self) -> _model.ModelType:
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0_Guidance":
        return Pi0_Guidance(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)
        
        camera_names = ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={name: image_spec for name in camera_names},
                image_masks={name: image_mask_spec for name in camera_names},
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
            )
        action_spec = jax.ShapeDtypeStruct(
            [batch_size, self.action_horizon, self.action_dim], jnp.float32
        )
        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        gemma_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        lora_filter = nnx_utils.PathRegex(".*lora.*")
        
        paligemma_has_lora = "lora" in self.paligemma_variant
        action_expert_has_lora = "lora" in self.action_expert_variant
        
        if not (paligemma_has_lora or action_expert_has_lora):
            return nnx.Nothing
        
        filters = []
        
        if paligemma_has_lora:
            filters.append(gemma_filter)
            if not action_expert_has_lora:
                filters.append(nnx.Not(action_expert_filter))
        elif action_expert_has_lora:
            filters.append(action_expert_filter)
        
        # Exclude LoRA params from freezing
        filters.append(nnx.Not(lora_filter))
        
        return nnx.All(*filters)


class Pi0_Guidance(_model.BaseModel):
    """Pi0 Guidance model with LIMoE integration."""
    
    # Indices for force extraction from state
    FORCE_START_IDX = 7
    FORCE_END_IDX = 13
    
    def __init__(self, config: Pi0_GuidanceConfig, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        
        self._config = config
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        
        # Initialize PaliGemma components
        self.PaliGemma = self._init_paligemma(
            config, paligemma_config, action_expert_config, rngs
        )
        
        # Projection layers
        self.state_proj = nnx.Linear(
            config.action_dim, action_expert_config.width, rngs=rngs
        )
        self.action_in_proj = nnx.Linear(
            config.action_dim, action_expert_config.width, rngs=rngs
        )
        self.action_out_proj = nnx.Linear(
            action_expert_config.width, config.action_dim, rngs=rngs
        )
        
        # Action-time MLP
        self.action_time_mlp_in = nnx.Linear(
            2 * action_expert_config.width, action_expert_config.width, rngs=rngs
        )
        self.action_time_mlp_out = nnx.Linear(
            action_expert_config.width, action_expert_config.width, rngs=rngs
        )
        
        # Force projection
        self.force_in_proj = nnx.Linear(
            config.force_dim, paligemma_config.width, rngs=rngs
        )
        
        # LIMoE block
        self.limoe = self._init_limoe(config, paligemma_config, action_expert_config, rngs)
    
    def _init_paligemma(
        self,
        config: Pi0_GuidanceConfig,
        paligemma_config,
        action_expert_config,
        rngs: nnx.Rngs,
    ) -> nnx.Dict:
        """Initialize PaliGemma LLM and image encoder."""
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
            )
        )
        llm.lazy_init(rngs=rngs, method="init")
        
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(
            next(iter(config.fake_obs().images.values())), train=False, rngs=rngs
        )
        
        return nnx.Dict(llm=llm, img=img)
    
    def _init_limoe(
        self,
        config: Pi0_GuidanceConfig,
        paligemma_config,
        action_expert_config,
        rngs: nnx.Rngs,
    ) -> nnx_bridge.ToNNX:
        """Initialize LIMoE block."""
        limoe = nnx_bridge.ToNNX(
            _limoe.LIMoEBlock(
                mlp_dim=paligemma_config.width,
                num_experts=config.num_experts,
                num_top_k=config.num_top_k,
                num_heads=paligemma_config.num_heads,
                out_dim=action_expert_config.width,
            )
        )
        # Initialize with dummy input
        dummy_input = jnp.zeros((32, 200, paligemma_config.width))
        limoe.lazy_init(dummy_input, True, rngs=rngs)
        return limoe

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> Tuple[Tokens, Mask, ARMask]:
        """Embed prefix tokens (images and language)."""
        tokens_list = []
        mask_list = []
        ar_mask_list = []
        
        # Embed images
        for name, image in obs.images.items():
            image_tokens, _ = self.PaliGemma.img(image, train=False)
            tokens_list.append(image_tokens)
            mask_list.append(
                einops.repeat(obs.image_masks[name], "b -> b s", s=image_tokens.shape[1])
            )
            ar_mask_list.extend([False] * image_tokens.shape[1])
        
        # Embed language tokens
        if obs.tokenized_prompt is not None:
            lang_tokens = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens_list.append(lang_tokens)
            mask_list.append(obs.tokenized_prompt_mask)
            ar_mask_list.extend([False] * lang_tokens.shape[1])
        
        return (
            jnp.concatenate(tokens_list, axis=1),
            jnp.concatenate(mask_list, axis=1),
            jnp.array(ar_mask_list),
        )

    @at.typecheck
    def embed_suffix(
        self,
        obs: _model.Observation,
        noisy_actions: _model.Actions,
        timestep: at.Float[at.Array, " b"],
    ) -> Tuple[Tokens, Mask, ARMask, at.Float[at.Array, "b 1 emb"]]:
        """Embed suffix tokens (state and action-time)."""
        batch_size = obs.state.shape[0]
        
        # State token
        state_token = self.state_proj(obs.state)[:, None, :]
        
        # Action-time tokens
        action_time_tokens = self._compute_action_time_tokens(noisy_actions, timestep)
        
        # Concatenate tokens
        tokens = jnp.concatenate([state_token, action_time_tokens], axis=1)
        
        # Build masks
        input_mask = jnp.ones((batch_size, 1 + self.action_horizon), dtype=jnp.bool_)
        ar_mask = jnp.array([True] + [True] + [False] * (self.action_horizon - 1))
        
        # Force tokens for LIMoE
        force = obs.state[:, self.FORCE_START_IDX:self.FORCE_END_IDX]
        force_tokens = self.force_in_proj(force)[:, None, :]
        
        return tokens, input_mask, ar_mask, force_tokens
    
    def _compute_action_time_tokens(
        self,
        noisy_actions: _model.Actions,
        timestep: at.Float[at.Array, " b"],
    ) -> at.Float[at.Array, "b ah emb"]:
        """Compute action-time embeddings."""
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features)
        time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
        
        action_tokens = self.action_in_proj(noisy_actions)
        
        combined = jnp.concatenate([action_tokens, time_tokens], axis=-1)
        output = self.action_time_mlp_in(combined)
        output = nnx.swish(output)
        output = self.action_time_mlp_out(output)
        
        return output

    @override
    def compute_loss(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        actions: _model.Actions,
        *,
        train: bool = False,
    ) -> at.Float[at.Array, "*b ah"]:
        """Compute flow matching loss."""
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        # Sample noise and time
        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        
        # Interpolate between actions and noise
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        # Embed prefix and suffix
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, force_tokens = self.embed_suffix(
            observation, x_t, time
        )
        
        # Forward pass
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions
        )

        # LIMoE processing: use full prefix_out
        limoe_input = jnp.concatenate([prefix_out, force_tokens], axis=1)
        limoe_out = self.limoe(limoe_input)

        # Compute velocity prediction
        v_t = self.action_out_proj(
            limoe_out[0][:, -self.action_horizon:] + suffix_out[:, -self.action_horizon:]
        )

        return jnp.mean(jnp.square(v_t - u_t), axis=-1)

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
    ) -> _model.Actions:
        """Sample actions using flow matching ODE integration."""
        observation = _model.preprocess_observation(None, observation, train=False)
        
        batch_size = observation.state.shape[0]
        dt = -1.0 / num_steps
        
        # Initialize with noise
        noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        # Cache prefix computation
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        prefix_positions = jnp.cumsum(prefix_mask, axis=1) - 1
        
        (prefix_out_cached, _), kv_cache = self.PaliGemma.llm(
            [prefix_tokens, None], mask=prefix_attn_mask, positions=prefix_positions
        )
        
        # Record prefix sequence length for later use
        prefix_seq_len = prefix_tokens.shape[1]
        prefix_len_per_batch = jnp.sum(prefix_mask, axis=-1)[:, None]

        def step(carry):
            x_t, time = carry
            
            # Embed suffix
            suffix_tokens, suffix_mask, suffix_ar_mask, force_tokens = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            
            # Build attention mask for suffix attending to prefix + suffix
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            full_attn_mask = jnp.concatenate([prefix_attn, suffix_attn_mask], axis=-1)
            
            # Compute positions
            positions = prefix_len_per_batch + jnp.cumsum(suffix_mask, axis=-1) - 1

            # Forward through LLM
            (_, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
            )

            # LIMoE processing: use full cached prefix output
            limoe_input = jnp.concatenate([prefix_out_cached, force_tokens], axis=1)
            limoe_out = self.limoe(limoe_input)

            # Compute velocity and update
            v_t = self.action_out_proj(
                limoe_out[0][:, -self.action_horizon:] + suffix_out[:, -self.action_horizon:]
            )
            
            return x_t + dt * v_t, time + dt

        def cond(carry):
            _, time = carry
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0