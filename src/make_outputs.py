"""Generate plots, demonstration GIF, dashboard and .keras export from
the measured results in results/data/. Run after final_evaluation."""
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from agents import featurize, save_keras, weights_to_jsonable
from dashboard_template import TEMPLATE
from experiments import DATA, MODELS, ROOT, deep_act, load_weights, scenario_bank
from warehouse_env import WarehouseEnv

PLOTS = ROOT / "results" / "plots"
GREEN, BLUE, ORANGE, GREY = "#087f71", "#2879bd", "#db9437", "#596b76"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 160})


def read_csv(name):
    with open(DATA / name) as f:
        return list(csv.DictReader(f))


def moving_avg(values, window=200):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def make_plots(results):
    PLOTS.mkdir(parents=True, exist_ok=True)
    # 0. Warehouse layouts (seed 166)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9),
                             gridspec_kw={"width_ratios": [6, 10]})
    for size, ax in ((6, axes[0]), (10, axes[1])):
        env = WarehouseEnv(size=size)
        for y in range(size):
            for x in range(size):
                colour = GREY if (x, y) in env.shelves else "#f4f8f7"
                ax.add_patch(plt.Rectangle((x, y), 1, 1, facecolor=colour,
                                           edgecolor="#dde5e7"))
        marks = [(env.start, GREEN, "R")]
        if size == 6:
            marks += [(env.fixed_pickup, ORANGE, "P"),
                      (env.fixed_drop, BLUE, "D")]
        else:
            marks += [(env.charger, "#80bd68", "C")]
        for (x, y), colour, label in marks:
            ax.add_patch(plt.Rectangle((x + .12, y + .12), .76, .76,
                                       facecolor=colour))
            ax.text(x + .5, y + .5, label, ha="center", va="center",
                    color="white", weight="bold", fontsize=9)
        ax.set_xlim(0, size); ax.set_ylim(size, 0); ax.set_aspect("equal")
        ax.set_xticks(range(size)); ax.set_yticks(range(size))
        ax.set_title(f"{'Small' if size == 6 else 'Large'} warehouse "
                     f"({size}x{size}, {len(env.shelves)} shelves)")
    fig.suptitle("Seed-166 layouts (R robot, P pickup, D drop-off, C charger)")
    fig.tight_layout(); fig.savefig(PLOTS / "layouts.png"); plt.close(fig)

    # 1. Q-learning curve
    rows = read_csv("train_qlearning_seed166.csv")
    rewards = np.array([float(r["reward"]) for r in rows])
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(rewards, color="#b5dcd4", lw=0.6, label="Episode reward")
    ax.plot(np.arange(199, len(rewards)), moving_avg(rewards),
            color=GREEN, lw=2, label="200-episode moving average")
    ax.set_xlabel("Training episode"); ax.set_ylabel("Episode reward")
    ax.set_title("Q-Learning learning curve - small warehouse (seed 166)")
    ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(PLOTS / "qlearning_curve.png"); plt.close(fig)

    # 2. Policy maps
    q = np.load(MODELS / "q_table_seed166.npy")
    env = WarehouseEnv(size=6)
    arrows = [(0, -0.32), (0, 0.32), (-0.32, 0), (0.32, 0)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8))
    for carrying, ax in enumerate(axes):
        for y in range(6):
            for x in range(6):
                if (x, y) in env.shelves:
                    ax.add_patch(plt.Rectangle((x, y), 1, 1, color=GREY))
                elif (x, y) == env.fixed_pickup:
                    ax.add_patch(plt.Rectangle((x, y), 1, 1, color=ORANGE))
                    ax.text(x + .5, y + .5, "P", ha="center", va="center",
                            color="white", weight="bold")
                elif (x, y) == env.fixed_drop:
                    ax.add_patch(plt.Rectangle((x, y), 1, 1, color=BLUE))
                    ax.text(x + .5, y + .5, "D", ha="center", va="center",
                            color="white", weight="bold")
                else:
                    dx, dy = arrows[int(np.argmax(q[x, y, carrying]))]
                    ax.annotate("", xy=(x + .5 + dx, y + .5 + dy),
                                xytext=(x + .5 - dx, y + .5 - dy),
                                arrowprops=dict(arrowstyle="->", color=GREEN))
        ax.set_xlim(0, 6); ax.set_ylim(6, 0); ax.set_aspect("equal")
        ax.set_xticks(range(6)); ax.set_yticks(range(6))
        ax.set_title("Before pickup" if carrying == 0 else "After pickup")
    fig.suptitle("Learned Q-Learning policy: argmax Q[x, y, carrying]")
    fig.tight_layout(); fig.savefig(PLOTS / "qlearning_policy.png")
    plt.close(fig)

    # 3. DQN vs Double DQN validation curves (mean +/- std, 3 seeds)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for algo, label, colour in (("dqn", "DQN", BLUE),
                                ("double_dqn", "Double DQN", GREEN)):
        curves = []
        for seed in (166, 167, 168):
            summary = json.loads((DATA / f"train_{algo}_seed{seed}.json")
                                 .read_text())
            curves.append([v["success_rate"]
                           for v in summary["validation_curve"]])
        episodes = [v["episode"] for v in summary["validation_curve"]]
        mean, std = np.mean(curves, axis=0), np.std(curves, axis=0)
        ax.plot(episodes, mean, color=colour, lw=2, label=label)
        ax.fill_between(episodes, mean - std, mean + std,
                        color=colour, alpha=0.18)
    ax.set_xlabel("Training episode"); ax.set_ylabel("Validation success (%)")
    ax.set_title("DQN vs Double DQN - validation success (mean ± std, 3 seeds)")
    ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(PLOTS / "dqn_vs_double_dqn.png"); plt.close(fig)

    # 4. Required results table as a chart
    labels = ["Random\nsmall", "Q-Learning\nsmall", "Random\nlarge",
              "DQN\nlarge", "Double DQN\nlarge", "Best +3\nshelves"]
    values = [results["random_small"]["success_rate"],
              results["qlearning"]["success_rate"]["mean"],
              results["random_large"]["success_rate"],
              results["dqn"]["success_rate"]["mean"],
              results["double_dqn"]["success_rate"]["mean"],
              results["stress_test"]["stress"]["success_rate"]]
    errors = [0, results["qlearning"]["success_rate"]["std"], 0,
              results["dqn"]["success_rate"]["std"],
              results["double_dqn"]["success_rate"]["std"], 0]
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    bars = ax.bar(labels, values, yerr=errors, capsize=4,
                  color=[GREY, GREEN, GREY, BLUE, GREEN, ORANGE])
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 2,
                f"{value:.0f}%", ha="center", weight="bold")
    ax.set_ylabel("Success rate (%)"); ax.set_ylim(0, 112)
    ax.set_title("Held-out test success - 100 greedy episodes per agent")
    fig.tight_layout(); fig.savefig(PLOTS / "results_summary.png")
    plt.close(fig)

    # 5. Ablations + stress
    labels = ["Double DQN\n(enhanced)", "Reward ablation\npickup +10→0",
              "State ablation\nbaseline 8", "Stress paired\noriginal",
              "Stress paired\n+3 shelves"]
    values = [results["double_dqn"]["success_rate"]["mean"],
              results["reward_ablation_pickup0"]["success_rate"]["mean"],
              results["state_ablation_baseline8"]["success_rate"]["mean"],
              results["stress_test"]["original"]["success_rate"],
              results["stress_test"]["stress"]["success_rate"]]
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    bars = ax.bar(labels, values,
                  color=[GREEN, ORANGE, GREY, BLUE, "#cb4a45"])
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 2,
                f"{value:.0f}%", ha="center", weight="bold")
    ax.set_ylabel("Success rate (%)"); ax.set_ylim(0, 112)
    ax.set_title("Controlled experiments (one change at a time)")
    fig.tight_layout(); fig.savefig(PLOTS / "ablations_stress.png")
    plt.close(fig)
    print("plots ->", PLOTS)


def _frame(env, trail, title, subtitle):
    cell, n, header = 52, env.size, 74
    img = Image.new("RGB", (n * cell, n * cell + header), (244, 247, 247))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, n * cell, header], fill=(24, 38, 48))
    d.text((14, 10), title, fill="white")
    d.text((14, 34), subtitle, fill=(181, 220, 212))
    for y in range(n):
        for x in range(n):
            box = [x * cell + 1, header + y * cell + 1,
                   (x + 1) * cell - 1, header + (y + 1) * cell - 1]
            colour = (89, 107, 118) if (x, y) in env.shelves else (255, 255, 255)
            d.rounded_rectangle(box, 6, fill=colour)
    if len(trail) > 1:
        pts = [((x + .5) * cell, header + (y + .5) * cell) for x, y in trail]
        d.line(pts, fill=(156, 207, 195), width=5)
    for pos, colour, label in ((env.pickup, (219, 148, 55), "P"),
                               (env.drop, (40, 121, 189), "D"),
                               (env.charger, (128, 189, 104), "C")):
        if pos and not (label == "P" and env.carrying):
            x, y = pos
            d.rounded_rectangle([x * cell + 10, header + y * cell + 10,
                                 (x + 1) * cell - 10,
                                 header + (y + 1) * cell - 10],
                                8, fill=colour)
            d.text(((x + .5) * cell - 4, header + (y + .5) * cell - 7),
                   label, fill="white")
    x, y = env.robot
    d.ellipse([x * cell + 4, header + y * cell + 4, (x + 1) * cell - 4,
               header + (y + 1) * cell - 4], fill=(213, 240, 232))
    d.rounded_rectangle([x * cell + 10, header + y * cell + 12,
                         (x + 1) * cell - 10, header + (y + 1) * cell - 12],
                        8, fill=(8, 127, 113))
    if env.carrying:
        d.rounded_rectangle([x * cell + 18, header + y * cell + 30,
                             (x + 1) * cell - 18, header + (y + 1) * cell - 14],
                            3, fill=(232, 166, 76))
    return img


def make_animation(results):
    """GIF: first 3 deliveries + first failure of the best model on the
    held-out test scenarios, in the order they occur."""
    best = results["best_model"]
    weights = load_weights(f"{best['algorithm']}_seed{best['seed']}")
    env = WarehouseEnv(size=10)
    act = deep_act(weights, env)
    label = ("Double DQN" if best["algorithm"] == "double_dqn" else "DQN") \
        + f" seed {best['seed']} (best model)"
    frames, successes, failures, episode_no = [], 0, 0, 0
    failure_source = "held-out test scenarios"
    for scenario in scenario_bank(env, 100, 2166):
        if successes >= 3 and failures >= 1:
            break
        # Dry-run first to know the outcome, then record if we need it.
        state, _ = env.reset(options=scenario)
        history = [(env.robot, env.carrying, env.battery, 0, 0)]
        total = 0
        while True:
            state, reward, terminated, truncated, info = env.step(act(state))
            total += reward
            history.append((env.robot, env.carrying, env.battery,
                            env.steps, total))
            if terminated or truncated:
                break
        success = info["success"]
        if success and successes >= 3:
            continue
        if not success and failures >= 1:
            continue
        episode_no += 1
        successes += success
        failures += (not success)
        outcome = "DELIVERED" if success else (
            "FAILED - battery empty" if info["battery_empty"]
            else "FAILED - step limit")
        # Replay the recorded history for frames.
        env.reset(options=scenario)
        trail = [env.robot]
        for i, (robot, carrying, battery, steps, total_r) in enumerate(history):
            env.robot, env.carrying = robot, carrying
            if robot not in trail[-1:]:
                trail.append(robot)
            frames.append(_frame(
                env, trail,
                f"WarehouseAI - {label} · demo episode {episode_no}",
                f"step {steps} · reward {total_r:.0f} · "
                f"battery {battery * 100:.0f}% · {outcome}"))
        frames.extend([frames[-1]] * 8)          # hold the outcome frame
    if failures == 0:
        # No failure occurred on the original layout (100% test success),
        # so record the first failure under the +3-shelves stress layout,
        # clearly labelled - the assignment asks for a failure if any
        # occurs, and this is where this model actually fails.
        from experiments import choose_extra_shelves
        stress_env = WarehouseEnv(size=10,
                                  extra_shelves=choose_extra_shelves())
        stress_act = deep_act(weights, stress_env)
        failure_source = "stress layout (+3 shelves), no failure on original"
        for scenario in scenario_bank(stress_env, 100, 3166):
            state, _ = stress_env.reset(options=scenario)
            history = [(stress_env.robot, stress_env.carrying,
                        stress_env.battery, 0, 0)]
            total = 0
            while True:
                state, reward, terminated, truncated, info = \
                    stress_env.step(stress_act(state))
                total += reward
                history.append((stress_env.robot, stress_env.carrying,
                                stress_env.battery, stress_env.steps, total))
                if terminated or truncated:
                    break
            if info["success"]:
                continue
            episode_no += 1
            failures += 1
            outcome = "STRESS FAILED - battery empty" \
                if info["battery_empty"] else "STRESS FAILED - step limit"
            stress_env.reset(options=scenario)
            trail = [stress_env.robot]
            for robot, carrying, battery, steps, total_r in history:
                stress_env.robot, stress_env.carrying = robot, carrying
                if robot not in trail[-1:]:
                    trail.append(robot)
                frames.append(_frame(
                    stress_env, trail,
                    f"WarehouseAI - {label} · demo episode {episode_no} "
                    f"(+3 shelves)",
                    f"step {steps} · reward {total_r:.0f} · "
                    f"battery {battery * 100:.0f}% · {outcome}"))
            frames.extend([frames[-1]] * 8)
            break
    out = ROOT / "animation" / "warehouseai_demo.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=220, loop=0)
    meta = {"model": label, "deliveries": successes, "failures": failures,
            "failure_source": failure_source, "frames": len(frames)}
    (ROOT / "animation" / "demo_meta.json").write_text(json.dumps(meta, indent=2))
    print("animation ->", out, meta)
    return meta


def build_dashboard(results):
    small, large = WarehouseEnv(size=6), WarehouseEnv(size=10)
    q = np.load(MODELS / "q_table_seed166.npy")
    models = []
    for algo, label in (("dqn", "DQN"), ("double_dqn", "Double DQN")):
        for seed in (166, 167, 168):
            models.append({
                "id": f"{algo}_{seed}",
                "label": f"{label} · seed {seed} - trained",
                "weights": weights_to_jsonable(
                    load_weights(f"{algo}_seed{seed}"))})
    rows = read_csv("train_qlearning_seed166.csv")
    rewards = np.array([float(r["reward"]) for r in rows])
    q_curve = [[int(i + 200), round(float(v), 2)] for i, v in
               enumerate(moving_avg(rewards)) if i % 100 == 0]

    def val_curve(algo):
        per_seed = []
        for seed in (166, 167, 168):
            summary = json.loads((DATA / f"train_{algo}_seed{seed}.json")
                                 .read_text())
            per_seed.append([v["success_rate"]
                             for v in summary["validation_curve"]])
        episodes = [v["episode"] for v in summary["validation_curve"]]
        return [[int(e), round(float(m), 1)]
                for e, m in zip(episodes, np.mean(per_seed, axis=0))]

    best = results["best_model"]
    data = {
        "layouts": {"small": small.layout_dict(),
                    "large": large.layout_dict()},
        "extraShelves": results["stress_test"]["extra_shelves"],
        "qTable": np.round(q, 4).tolist(),
        "models": models,
        "bestModelId": f"{best['algorithm']}_{best['seed']}",
        "results": results,
        "curves": {"qlearning": q_curve, "dqnVal": val_curve("dqn"),
                   "ddqnVal": val_curve("double_dqn")},
        "policy": [[ [int(np.argmax(q[x, y, c])) for y in range(6)]
                     for x in range(6)] for c in range(2)],
        "vivaNotes": VIVA_NOTES,
    }
    html = TEMPLATE.replace("__DATA_JSON__", json.dumps(data))
    (ROOT / "dashboard.html").write_text(html)
    print("dashboard ->", ROOT / "dashboard.html",
          f"({len(html) / 1024:.0f} KB)")


VIVA_NOTES = [
    "<b>Environment.</b> <code>WarehouseEnv</code> inherits <code>gymnasium.Env</code> and passes <code>check_env</code> in both modes. Seed S=166 (last three digits of 15166) places the shelves; a BFS check rejects any layout where a free cell is unreachable. Rewards replace the −1 step reward: collision −5, pickup +10, delivery +20, battery empty −20.",
    "<b>Q-Learning.</b> Own NumPy implementation, α=0.1, γ=0.99, ε-greedy decaying 1.0→0.05, 5,000 episodes. Table size: small 6×6×2×4 = 288 values; large would need 100×100×100×51×2×4 = 408,000,000 values ≈ 1.63 GB - and almost every state would never be visited, which is why a neural network generalises instead.",
    "<b>DQN / Double DQN.</b> 21→128→128→4 network (ReLU hidden, linear Q outputs), experience replay (50,000), target network synced every 500 steps, Huber loss, Adam, γ=0.95, ε 1.0→0.05, 8,000 episodes per seed. Double DQN differs in one line: the online network picks the next action, the target network values it, reducing overestimation.",
    "<b>Stage-3 improvements (described and ablated).</b> (1) Enhanced state: the assignment's 8 values plus relative robot→pickup/drop/target/charger offsets, target distance and 4 local blocked-cell sensors (21 total). (2) Curriculum: first 25% of episodes place targets within Manhattan distance 4, next 25% within 7, then fully random - a random robot almost never earns +10/+20 in the full warehouse, so easy missions teach the value signal first. The state ablation reruns Double DQN with only the baseline 8 values.",
    "<b>Fair comparison.</b> Same layout, budget and hyperparameters for DQN and Double DQN; seeds 166/167/168; checkpoints selected on a validation bank (seed 1166), final numbers on a separate held-out test bank (seed 2166), 100 greedy episodes each.",
    "<b>Experiments.</b> Reward ablation retrains Double DQN with pickup reward 0 instead of +10 - everything else identical. Stress test freezes the best model and adds exactly 3 shelves; the same 100 paired scenarios are run on both layouts, so the drop is attributable to the shelves alone.",
    "<b>Honest limits.</b> This is a grid simulator: no localisation noise, no dynamic obstacles, no safety layer. A real warehouse robot would need sensing, motion control and fail-safes before any deployment.",
]


def main():
    results = json.loads((DATA / "final_results.json").read_text())
    shutil.copy(MODELS / "q_table_seed166.npy", MODELS / "q_table.npy")
    best = results["best_model"]
    weights = load_weights(f"{best['algorithm']}_seed{best['seed']}")
    save_keras(weights, str(MODELS / "best_model.keras"))
    print("keras ->", MODELS / "best_model.keras", best)
    make_plots(results)
    make_animation(results)
    build_dashboard(results)


if __name__ == "__main__":
    main()
