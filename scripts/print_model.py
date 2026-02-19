import jax
from flax import nnx
from openpi.training.config import get_config
from openpi.training.utils import array_tree_to_info

cfg = get_config("pi05_flexiv_effort_history")
model = cfg.model.create(jax.random.key(0))

print("=== Model ===")
print(model)
print("\n=== Params (shape@dtype) ===")
print(array_tree_to_info(nnx.state(model)))