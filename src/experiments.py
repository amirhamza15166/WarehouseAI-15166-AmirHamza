"""Training + evaluation pipeline. Every number in the report comes from
the CSV/JSON files this module writes - nothing is typed in by hand.

Protocol (fair comparison):
* Shelf layout seed S=166 for every run; training seeds 166, 167, 168.
* Validation bank (seed 1166, 50 scenarios) selects the checkpoint.
* Held-out test bank (seed 2166, 100 scenarios) is used once, for the
  final table. The same test scenarios are used for every large agent.
* DQN and Double DQN get identical budgets/hyperparameters; the only
  difference is the Bellman target. The reward ablation changes only
  the pickup reward (+10 -> 0). The stress test adds exactly 3 shelves
  to the frozen best model - no retraining.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from agents import DQNAgent, MLP, featurize, train_q_learning
from warehouse_env import SEED, WarehouseEnv, _connected

ROOT = Path(__file__).resolve().parent.parent
DATA, MODELS = ROOT / "results" / "data", ROOT / "models"
EPISODES = 8000            # deep-RL training budget (episodes per run)
VAL_SEED, TEST_SEED, STRESS_SEED = 1166, 2166, 3166


def scenario_bank(env, n, seed):
    rng, free, bank = np.random.default_rng(seed), env.free_cells(), []
    for _ in range(n):
        idx = rng.choice(len(free), size=3, replace=False)
        bank.append({"robot": free[idx[0]], "pickup": free[idx[1]],
                     "drop": free[idx[2]]})
    return bank


def evaluate(env, act, scenarios=None, episodes=100, seed=4166):
    """Greedy evaluation. `act(state)->action`. Returns (rows, summary)."""
    rows = []
    for i in range(episodes):
        options = scenarios[i] if scenarios else None
        state, _ = env.reset(seed=seed + i, options=options)
        total = collisions = steps = picked = 0
        success = battery_fail = timeout = False
        while True:
            state, reward, terminated, truncated, info = env.step(act(state))
            total += reward
            collisions += info["collision"]
            picked = picked or info["picked_up"]
            steps += 1
            success, battery_fail = info["success"], info["battery_empty"]
            timeout = truncated
            if terminated or truncated:
                break
        rows.append({"episode": i + 1, "success": int(success),
                     "steps": steps, "collisions": collisions,
                     "return": round(total, 2), "picked_up": int(picked),
                     "battery_failure": int(battery_fail),
                     "timeout": int(timeout)})
    summary = {
        "episodes": episodes,
        "success_rate": round(100 * np.mean([r["success"] for r in rows]), 2),
        "mean_steps": round(float(np.mean([r["steps"] for r in rows])), 2),
        "collisions_per_episode": round(
            float(np.mean([r["collisions"] for r in rows])), 3),
        "mean_return": round(float(np.mean([r["return"] for r in rows])), 2),
        "pickup_rate": round(100 * np.mean([r["picked_up"] for r in rows]), 2),
        "battery_failure_rate": round(
            100 * np.mean([r["battery_failure"] for r in rows]), 2),
        "timeout_rate": round(100 * np.mean([r["timeout"] for r in rows]), 2)}
    return rows, summary


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def deep_act(weights, env=None, mode="enhanced"):
    net = MLP(np.random.default_rng(0), in_dim=weights[0].shape[0])
    net.set_weights(weights)
    shelves = env.shelves if env is not None else []
    return lambda s: int(np.argmax(
        net.q_values(featurize(s, shelves, mode=mode))))


def train_deep(algorithm, seed, pickup_reward=10.0, episodes=EPISODES,
               mode="enhanced"):
    """Train one DQN / Double DQN run; keep the best-validation weights."""
    double = algorithm == "double_dqn"
    env = WarehouseEnv(size=10, pickup_reward=pickup_reward)
    val_bank = scenario_bank(env, 50, VAL_SEED)
    agent = DQNAgent(seed=seed, double=double, gamma=0.95, lr=5e-4,
                     in_dim=21 if mode == "enhanced" else 8)
    # Curriculum (Stage-3 improvement, same for every deep run): the
    # first 25% of episodes place pickup/drop within Manhattan distance
    # 4, the next 25% within 7, the rest are fully random. Sparse
    # +10/+20 rewards are almost never seen by a random robot in the
    # full 10x10 warehouse, so easy missions teach the value of moving
    # toward the target before the full task is introduced.
    curr_rng = np.random.default_rng(seed + 999)
    free = env.free_cells()

    def curriculum_reset(ep):
        if ep >= 0.5 * episodes:
            return env.reset(seed=seed * 100_000 + ep)
        limit = 4 if ep < 0.25 * episodes else 7
        for _ in range(200):
            robot = free[curr_rng.integers(len(free))]
            near = [c for c in free if c != robot and
                    abs(c[0]-robot[0]) + abs(c[1]-robot[1]) <= limit]
            pickup = near[curr_rng.integers(len(near))]
            near2 = [c for c in free if c not in (robot, pickup) and
                     abs(c[0]-pickup[0]) + abs(c[1]-pickup[1]) <= limit]
            if near2:
                drop = near2[curr_rng.integers(len(near2))]
                return env.reset(options={"robot": robot, "pickup": pickup,
                                          "drop": drop})
        return env.reset(seed=seed * 100_000 + ep)
    history, val_curve = [], []
    best_key, best_weights = None, None
    total_steps, started = 0, time.time()
    for ep in range(episodes):
        epsilon = max(0.05, 1.0 - 0.95 * ep / (0.5 * episodes))
        state, _ = curriculum_reset(ep)
        total = collisions = steps = 0
        losses, success = [], False
        while True:
            action = agent.act(featurize(state, env.shelves, mode=mode), epsilon)
            nxt, reward, terminated, truncated, info = env.step(action)
            agent.buffer.add(featurize(state, env.shelves, mode=mode), action,
                             reward / 10.0, featurize(nxt, env.shelves, mode=mode),  # reward scale
                             terminated)
            state, total, steps = nxt, total + reward, steps + 1
            collisions += info["collision"]
            success = info["success"]
            total_steps += 1
            if agent.buffer.size >= 1000 and total_steps % 2 == 0:
                losses.append(agent.learn())
            if total_steps % 500 == 0:
                agent.sync_target()
            if terminated or truncated:
                break
        history.append({"episode": ep + 1, "reward": round(total, 2),
                        "steps": steps, "collisions": collisions,
                        "success": int(success),
                        "epsilon": round(epsilon, 4),
                        "loss": round(float(np.mean(losses)), 5) if losses else ""})
        if (ep + 1) % 500 == 0 or ep + 1 == episodes:
            _, val = evaluate(env, deep_act(agent.online.get_weights(), env, mode),
                              val_bank, episodes=50)
            val_curve.append({"episode": ep + 1, **val})
            key = (val["success_rate"], -val["collisions_per_episode"],
                   -val["mean_steps"])
            if best_key is None or key > best_key:
                best_key, best_weights = key, agent.online.get_weights()
            print(f"{algorithm} seed={seed} ep={ep+1} eps={epsilon:.3f} "
                  f"val_success={val['success_rate']}% "
                  f"val_steps={val['mean_steps']}", flush=True)
    tag = f"{algorithm}_seed{seed}" + ("_pickup0" if pickup_reward == 0 else "") \
        + ("_baseline8" if mode == "baseline" else "")
    np.savez(MODELS / f"{tag}.npz",
             **{f"w{i}": w for i, w in enumerate(best_weights)})
    write_csv(DATA / f"train_{tag}.csv", history)
    summary = {"algorithm": algorithm, "seed": seed,
               "pickup_reward": pickup_reward, "episodes": episodes,
               "feature_mode": mode,
               "total_env_steps": total_steps, "updates": agent.updates,
               "train_seconds": round(time.time() - started, 1),
               "validation_curve": val_curve,
               "best_validation": max(val_curve,
                                      key=lambda v: v["success_rate"])}
    (DATA / f"train_{tag}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in
                      ("algorithm", "seed", "total_env_steps",
                       "best_validation")}, indent=2))
    return summary


def load_weights(tag):
    data = np.load(MODELS / f"{tag}.npz")
    return [data[f"w{i}"] for i in range(6)]


def choose_extra_shelves():
    """Exactly 3 extra shelves, seed 466, layout stays connected."""
    env = WarehouseEnv(size=10)
    rng = np.random.default_rng(SEED + 300)
    candidates = [c for c in env.free_cells()]          # excludes charger
    for _ in range(10_000):
        idx = rng.choice(len(candidates), size=3, replace=False)
        extra = sorted(candidates[i] for i in idx)
        if _connected(10, env.base_shelves + extra):
            return extra
    raise RuntimeError("no connected stress layout")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True,
                        choices=["qlearning", "random", "dqn", "double_dqn",
                                 "reward_ablation", "state_ablation",
                                 "final_evaluation"])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    if args.task in ("dqn", "double_dqn"):
        train_deep(args.task, args.seed, episodes=args.episodes)
    elif args.task == "state_ablation":
        train_deep("double_dqn", args.seed, episodes=args.episodes,
                   mode="baseline")
    elif args.task == "reward_ablation":
        train_deep("double_dqn", args.seed, pickup_reward=0.0,
                   episodes=args.episodes)
    elif args.task == "qlearning":
        env = WarehouseEnv(size=6)
        agent, history = train_q_learning(env, seed=args.seed)
        write_csv(DATA / f"train_qlearning_seed{args.seed}.csv", history)
        np.save(MODELS / f"q_table_seed{args.seed}.npy", agent.q)
        rows, summary = evaluate(
            env, lambda s: int(np.argmax(agent.q[tuple(s)])))
        write_csv(DATA / f"eval_qlearning_seed{args.seed}.csv", rows)
        print("Q-learning", args.seed, summary)
    elif args.task == "random":
        for size in (6, 10):
            env = WarehouseEnv(size=size)
            rng = np.random.default_rng(4166)
            bank = scenario_bank(env, 100, TEST_SEED) if size == 10 else None
            rows, summary = evaluate(env, lambda s: int(rng.integers(4)),
                                     bank)
            write_csv(DATA / f"eval_random_{size}x{size}.csv", rows)
            print(f"Random {size}x{size}", summary)
    elif args.task == "final_evaluation":
        final_evaluation()


def final_evaluation():
    """Held-out test table + stress test, from saved checkpoints only."""
    results = {"seed_S": SEED, "training_seeds": [166, 167, 168]}
    small, large = WarehouseEnv(size=6), WarehouseEnv(size=10)
    test_bank = scenario_bank(large, 100, TEST_SEED)
    (DATA / "layouts.json").write_text(json.dumps(
        {"small": small.layout_dict(), "large": large.layout_dict()},
        indent=2))

    rng = np.random.default_rng(4166)
    for name, env, bank in (("random_small", small, None),
                            ("random_large", large, test_bank)):
        rows, results[name] = evaluate(
            env, lambda s: int(rng.integers(4)), bank)
        write_csv(DATA / f"eval_{name}.csv", rows)

    q_runs = []
    for seed in (166, 167, 168):
        q = np.load(MODELS / f"q_table_seed{seed}.npy")
        rows, summary = evaluate(small,
                                 lambda s, q=q: int(np.argmax(q[tuple(s)])))
        write_csv(DATA / f"eval_qlearning_seed{seed}.csv", rows)
        q_runs.append({"seed": seed, **summary})
    results["qlearning"] = {"per_seed": q_runs, **_mean_std(q_runs)}

    for algorithm in ("dqn", "double_dqn"):
        runs = []
        for seed in (166, 167, 168):
            weights = load_weights(f"{algorithm}_seed{seed}")
            rows, summary = evaluate(large, deep_act(weights, large), test_bank)
            write_csv(DATA / f"eval_{algorithm}_seed{seed}.csv", rows)
            val = json.loads((DATA / f"train_{algorithm}_seed{seed}.json")
                             .read_text())["best_validation"]
            runs.append({"seed": seed, "validation": val, **summary})
        results[algorithm] = {"per_seed": runs, **_mean_std(runs)}

    ablation = []
    for seed in (166, 167, 168):
        weights = load_weights(f"double_dqn_seed{seed}_pickup0")
        rows, summary = evaluate(large, deep_act(weights, large), test_bank)
        write_csv(DATA / f"eval_reward_ablation_seed{seed}.csv", rows)
        ablation.append({"seed": seed, **summary})
    results["reward_ablation_pickup0"] = {
        "per_seed": ablation, **_mean_std(ablation)}

    state_ablation = []
    for seed in (166, 167, 168):
        weights = load_weights(f"double_dqn_seed{seed}_baseline8")
        rows, summary = evaluate(
            large, deep_act(weights, large, mode="baseline"), test_bank)
        write_csv(DATA / f"eval_state_ablation_seed{seed}.csv", rows)
        state_ablation.append({"seed": seed, **summary})
    results["state_ablation_baseline8"] = {
        "per_seed": state_ablation, **_mean_std(state_ablation)}

    # Best model = highest validation success (chosen before testing).
    candidates = [(r["validation"]["success_rate"],
                   -r["validation"]["collisions_per_episode"],
                   algorithm, r["seed"])
                  for algorithm in ("dqn", "double_dqn")
                  for r in results[algorithm]["per_seed"]]
    _, _, best_algo, best_seed = max(candidates)
    results["best_model"] = {"algorithm": best_algo, "seed": best_seed}
    weights = load_weights(f"{best_algo}_seed{best_seed}")
    np.savez(MODELS / "best_model_weights.npz",
             **{f"w{i}": w for i, w in enumerate(weights)})

    extra = choose_extra_shelves()
    stress_env = WarehouseEnv(size=10, extra_shelves=extra)
    stress_bank = scenario_bank(stress_env, 100, STRESS_SEED)
    rows, original = evaluate(large, deep_act(weights, large), stress_bank)
    write_csv(DATA / "eval_best_original_paired.csv", rows)
    rows, stress = evaluate(stress_env, deep_act(weights, stress_env), stress_bank)
    write_csv(DATA / "eval_best_stress.csv", rows)
    results["stress_test"] = {
        "extra_shelves": [list(c) for c in extra],
        "paired_scenarios": 100, "original": original, "stress": stress,
        "success_drop_points": round(
            original["success_rate"] - stress["success_rate"], 2)}
    (DATA / "final_results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


def _mean_std(runs):
    out = {}
    for key in ("success_rate", "mean_steps", "collisions_per_episode",
                "mean_return", "pickup_rate", "battery_failure_rate",
                "timeout_rate"):
        values = [r[key] for r in runs]
        out[key] = {"mean": round(float(np.mean(values)), 2),
                    "std": round(float(np.std(values, ddof=1)), 2)}
    return out


if __name__ == "__main__":
    main()
