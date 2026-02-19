import jax
from flax import nnx
from openpi.training.config import get_config
from openpi.training.utils import array_tree_to_info
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Model inspection script")
    parser.add_argument("--config", type=str, default="pi05_flexiv_forcevla", help="Config name")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    return parser.parse_args()

def main():
    args = parse_args()
    
    cfg = get_config(args.config)
    model = cfg.model.create(jax.random.key(args.seed))

    print("=== Model ===")
    print(model)
    print("\n=== Params (shape@dtype) ===")
    print(array_tree_to_info(nnx.state(model)))

if __name__ == "__main__":
    main()