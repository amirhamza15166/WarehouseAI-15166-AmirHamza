"""Live demo: load the saved best .keras model and run it in the large
warehouse. Usage:
    python run_demo.py                 # 5 greedy episodes, printed grid
    python run_demo.py --episodes 10 --seed 42
For the interactive demo (move pickup/drop live), open dashboard.html.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "numpy")
sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np  # noqa: E402

from agents import MLP, featurize, load_keras_weights  # noqa: E402
from warehouse_env import ACTION_NAMES, WarehouseEnv  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2166)
    args = parser.parse_args()

    weights = load_keras_weights(
        str(Path(__file__).parent / "models" / "best_model.keras"))
    net = MLP(np.random.default_rng(0), in_dim=weights[0].shape[0])
    net.set_weights(weights)
    env = WarehouseEnv(size=10, render_mode="human")
    successes = 0
    for episode in range(args.episodes):
        state, info = env.reset(seed=args.seed + episode)
        print(f"\n=== Episode {episode + 1}: robot {info['robot']} "
              f"pickup {info['pickup']} drop {info['drop']} ===")
        total = 0.0
        while True:
            q = net.q_values(featurize(state, env.shelves))
            action = int(np.argmax(q))
            state, reward, terminated, truncated, info = env.step(action)
            total += reward
            print(f"step {info['steps']:3d} {ACTION_NAMES[action]:5s} "
                  f"Q={np.round(q, 2)} reward={reward:+.0f} "
                  f"battery={info['battery'] * 100:.0f}% "
                  f"carrying={info['carrying']}")
            if terminated or truncated:
                outcome = "DELIVERED" if info["success"] else "FAILED"
                successes += info["success"]
                print(f"--- {outcome} in {info['steps']} steps, "
                      f"total reward {total:.0f} ---")
                env.render()
                break
    print(f"\nDelivered {successes}/{args.episodes} episodes.")


if __name__ == "__main__":
    main()
