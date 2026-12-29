"""Rerun the complete WarehouseAI pipeline from scratch.

    python run_all.py            # full pipeline (deep training ~30-60 min
                                 # on CPU; runs are sequential here)
    python run_all.py --quick    # smoke test with tiny budgets

Stages: tests -> random baselines -> Q-Learning (seeds 166-168) ->
DQN + Double DQN (166-168) -> reward ablation -> state ablation ->
held-out evaluation + stress test -> plots/GIF/dashboard/.keras ->
PDF report. Every number in the report and dashboard is regenerated
from the raw CSV/JSON written by these stages.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
PY = sys.executable


def run(*args, env_extra=None):
    env = {**os.environ, "KERAS_BACKEND": "numpy", **(env_extra or {})}
    print("\n$ python", " ".join(args), flush=True)
    subprocess.run([PY, *args], cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="tiny budgets, just to verify the pipeline")
    args = parser.parse_args()
    episodes = "60" if args.quick else "8000"

    run("-m", "pytest", "tests", "-q")
    run("src/experiments.py", "--task", "random")
    for seed in (166, 167, 168):
        run("src/experiments.py", "--task", "qlearning", "--seed", str(seed))
    for task in ("dqn", "double_dqn", "reward_ablation", "state_ablation"):
        for seed in (166, 167, 168):
            run("src/experiments.py", "--task", task, "--seed", str(seed),
                "--episodes", episodes)
    run("src/experiments.py", "--task", "final_evaluation")
    run("src/make_outputs.py")
    run("src/make_report.py")
    print("\nDone. Open dashboard.html, or run: python run_demo.py")


if __name__ == "__main__":
    main()
