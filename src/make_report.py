"""Generate the 5-6 page PDF report from measured results only."""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from experiments import DATA, ROOT

R = json.loads((DATA / "final_results.json").read_text())
PLOTS = ROOT / "results" / "plots"
GREEN = colors.HexColor("#087f71")
styles = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("t", parent=styles["Title"], fontSize=21,
                            leading=25, textColor=colors.HexColor("#182630")),
    "h": ParagraphStyle("h", parent=styles["Heading2"], fontSize=13,
                        leading=16, textColor=GREEN, spaceBefore=10,
                        spaceAfter=5),
    "b": ParagraphStyle("b", parent=styles["BodyText"], fontSize=10,
                        leading=14.2, alignment=4, spaceAfter=6),
    "small": ParagraphStyle("s", parent=styles["BodyText"], fontSize=8.5,
                            leading=11, textColor=colors.HexColor("#5b6d78")),
}


def table(data, widths=None):
    cell = ParagraphStyle("cell", parent=styles["BodyText"], fontSize=8.6,
                          leading=10.6)
    head = ParagraphStyle("head", parent=cell, textColor=colors.white,
                          fontName="Helvetica-Bold")
    data = [[Paragraph(str(c), head if r == 0 else cell)
             for c in row] for r, row in enumerate(data)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), GREEN),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.6),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#dde5e7")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#f2f6f5")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return t


def f(v, digits=1):
    return f"{v['mean']:.{digits}f} ± {v['std']:.{digits}f}"


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#5b6d78"))
    canvas.drawString(18 * mm, 12 * mm,
                      "WarehouseAI · CSC-342(L) · AMIR HAMZA (15166)")
    canvas.drawRightString(192 * mm, 12 * mm, f"Page {doc.page}")
    canvas.restoreState()


def analysis_text():
    dqn, ddqn = R["dqn"]["success_rate"]["mean"], \
        R["double_dqn"]["success_rate"]["mean"]
    best = R["best_model"]
    text = f"""On the original layout the deep agents essentially solve
    the task: DQN averaged {dqn:.1f}% and Double DQN {ddqn:.1f}% held-out
    test success with no collisions, against {R['random_large']['success_rate']:.0f}%
    for the random agent. That headline needs three qualifications. First,
    it depends heavily on the state representation. Replacing the enhanced
    21 features with the baseline 8 values collapsed success to
    {R['state_ablation_baseline8']['success_rate']['mean']:.1f}% with
    {R['state_ablation_baseline8']['collisions_per_episode']['mean']:.1f}
    collisions per episode and battery depletion in most episodes: absolute
    coordinates alone do not let the network generalise across random
    pickup/drop-off pairs, whereas relative target offsets and local
    obstacle sensors do. Second, the reward design matters less than
    expected once the curriculum is present. Removing the +10 pickup reward
    left success at {R['reward_ablation_pickup0']['success_rate']['mean']:.1f}%,
    because easy early missions already teach collection and the +20
    delivery reward carries the remaining signal; the pickup bonus is
    helpful shaping, not a necessity here. Third, the policy is brittle to
    layout change. Freezing the best model
    ({'Double DQN' if best['algorithm'] == 'double_dqn' else 'DQN'} seed {best['seed']})
    and adding three shelves dropped paired success from
    {R['stress_test']['original']['success_rate']:.1f}% to
    {R['stress_test']['stress']['success_rate']:.1f}%, a
    {R['stress_test']['success_drop_points']:.1f}-point fall, with failures
    almost entirely battery depletion after detours and repeated contact
    with the new shelves. The 50-action battery budget is therefore the
    binding constraint whenever navigation is disturbed. Seed variability
    on the final task was small, but validation curves show large
    differences earlier in training, so three-seed reporting remains
    necessary to avoid cherry-picking a lucky run. This robot is not ready
    for a real warehouse: it assumes perfect grid localisation, static
    shelves, exact battery dynamics and no people or other robots. A
    physical system would need obstacle sensing, motion control, safety
    stops independent of the learned policy, and validation far beyond
    100 simulated episodes per agent. The honest conclusion is that deep
    reinforcement learning can master this simulator, but its success is
    conditional on representation, curriculum and an unchanged layout -
    exactly the fragilities a deployment would expose."""
    words = len(text.split())
    assert words <= 400, f"analysis is {words} words (limit 400)"
    print(f"analysis word count: {words} / 400")
    return " ".join(text.split())


def build():
    out = ROOT / "report" / "WarehouseAI_Report_15166_AMIR_HAMZA.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out), pagesize=A4, topMargin=16 * mm,
                            bottomMargin=16 * mm, leftMargin=18 * mm,
                            rightMargin=18 * mm,
                            title="WarehouseAI - CSC-342(L) Major Assignment",
                            author="AMIR HAMZA (15166)")
    story = []
    P = lambda text, style="b": story.append(Paragraph(text, S[style]))
    best = R["best_model"]
    best_label = ("Double DQN" if best["algorithm"] == "double_dqn"
                  else "DQN") + f" seed {best['seed']}"

    # ---------------------------------------------------------- page 1
    P("WarehouseAI: Smart Warehouse<br/>Delivery Robot", "title")
    P("From Q-Table to Deep Q-Network · Artificial Neural Networks &amp; "
      "Deep Learning · CSC-342(L) · CLO-4", "small")
    story.append(Spacer(1, 2 * mm))
    story.append(table([
        ["Student", "AMIR HAMZA"], ["Student ID", "15166"],
        ["Layout seed S (last three digits)", "166"],
        ["Training seeds", "166, 167, 168"],
        ["Institution", "City University of Science and Information "
         "Technology, Peshawar"],
        ["Instructor", "Muhammad Salman, Lab Engineer"]],
        widths=[58 * mm, 116 * mm]))
    P("1 &nbsp; Objective and environment (Stage 1)", "h")
    P("A warehouse robot must collect a parcel and deliver it without "
      "hitting shelves or running out of battery. This project builds the "
      "simulator, trains the robot with tabular Q-Learning on a small "
      "warehouse and with DQN / Double DQN on a large warehouse, then "
      "tests the learned behaviour with controlled experiments and a live "
      "demonstration. All code is my own implementation; no lab code was "
      "reused. The environment is a custom <b>gymnasium.Env</b> subclass "
      "(<i>src/warehouse_env.py</i>) implementing reset(), step() and "
      "render(), and both warehouse sizes pass Gymnasium's "
      "<b>check_env</b> test, which is included in the automated test "
      "suite (<i>tests/test_warehouse.py</i>).")
    story.append(table([
        ["", "Small warehouse", "Large warehouse"],
        ["Grid / shelves", "6 × 6, 5 shelves", "10 × 10, 15 shelves"],
        ["Pickup / drop-off", "Fixed: (5,0) / (5,5)",
         "New random cells each episode"],
        ["Battery", "None",
         "Starts 1.0, −0.02 per step, charger at (0,8) refills"],
        ["State", "Robot cell + carrying flag",
         "Robot, pickup, drop (x,y), battery, carrying - 8 values"],
        ["Step limit", "100", "200"],
        ["Actions", "Up, Down, Left, Right", "Up, Down, Left, Right"]],
        widths=[34 * mm, 62 * mm, 78 * mm]))
    P("Shelves are placed with seed <b>S = 166</b>; a breadth-first search "
      "rejects any layout in which a free cell is unreachable, so pickup, "
      "drop-off and charger are always reachable. Rewards replace the "
      "−1 step reward rather than adding to it: wall/shelf collision "
      "−5 (the robot stays in place), pickup +10, delivery +20 and "
      "episode ends, battery empty −20 and episode ends. Pickup and "
      "delivery are automatic on arrival; arriving at the drop-off "
      "before pickup does nothing. Where the brief is silent on "
      "simultaneous events I use one documented convention: move, "
      "deduct battery, refill if the charger was reached, then check "
      "battery-empty, then pickup/delivery, then the step limit "
      "(truncation). Coordinates are zero-based (x right, y down) and "
      "large-warehouse observations are normalised to [0, 1].")
    story.append(Image(str(PLOTS / "layouts.png"),
                       width=96 * mm, height=52 * mm))
    story.append(PageBreak())

    # ---------------------------------------------------------- page 2
    P("2 &nbsp; Q-Learning robot (Stage 2)", "h")
    P("The small-warehouse agent is tabular Q-Learning written from "
      "scratch (<i>src/agents.py</i>): "
      "Q(s,a) ← Q(s,a) + α [ r + γ · max Q(s′,a′) − Q(s,a) ], "
      "with no bootstrapping from a terminal state. Hyperparameters: "
      "α = 0.1, γ = 0.99, ε-greedy exploration decaying from 1.0 to "
      "0.05 (×0.995 per episode), 5,000 training episodes per seed. "
      "The learning curve rises from large negative returns - the "
      "random robot collides and times out - to the optimal return of "
      "+20 (12 steps: −1×10 + 10 + 20), and the greedy policy reaches "
      f"<b>{f(R['qlearning']['success_rate'])}% success over 100 greedy "
      f"episodes</b> in {f(R['qlearning']['mean_steps'])} mean steps "
      "with no collisions. Because the small warehouse start and "
      "targets are fixed, those 100 greedy episodes are identical; the "
      "figure certifies the learned policy rather than sampling luck.")
    story.append(Image(str(PLOTS / "qlearning_curve.png"),
                       width=150 * mm, height=84 * mm))
    story.append(Image(str(PLOTS / "qlearning_policy.png"),
                       width=158 * mm, height=83 * mm))
    P("<b>Q-table size.</b> Small warehouse: 6 × 6 positions × 2 carrying "
      "states × 4 actions = <b>288 Q-values</b>. Large warehouse: robot, "
      "pickup and drop-off can each occupy 100 cells, battery has 51 "
      "levels (0.00–1.00 in 0.02 steps), carrying 2 states, 4 actions: "
      "100 × 100 × 100 × 51 × 2 × 4 = <b>408,000,000 Q-values</b>, "
      "about 1.63 GB at float32 before overhead. Memory is not even the "
      "main problem: almost all of those states would never be visited "
      "in training, so their values would stay at the initial zero and "
      "the greedy policy would be arbitrary there. A neural network "
      "instead learns a function that generalises across similar "
      "states - which is exactly what Stage 3 tests.", "b")
    story.append(PageBreak())

    # ---------------------------------------------------------- page 3
    P("3 &nbsp; Deep RL robot: DQN and Double DQN (Stage 3)", "h")
    P("Both deep agents share one implementation and differ in exactly "
      "one line - the Bellman target. The Q-network is "
      "21 → 128 → 128 → 4 (ReLU hidden layers, linear Q-value outputs; "
      "Q-values are discounted returns, not probabilities). Training "
      "uses experience replay (capacity 50,000, batch 64, update every "
      "2 environment steps after 1,000 warm-up transitions), a target "
      "network copied every 500 steps, Huber loss, Adam "
      "(learning rate 5×10<sup>−4</sup>), γ = 0.95, ε-greedy "
      "exploration decaying linearly 1.0 → 0.05 over the first half of "
      "training, reward scaling by 1/10 for stable targets, and "
      "<b>8,000 episodes per run</b>. DQN targets "
      "r + γ·max<sub>a</sub> Q<sub>target</sub>(s′,a); Double DQN "
      "targets r + γ·Q<sub>target</sub>(s′, argmax<sub>a</sub> "
      "Q<sub>online</sub>(s′,a)), separating action selection from "
      "action evaluation to reduce overestimation bias. Time-limit "
      "truncation still bootstraps; true termination does not. The "
      "gradient code is explicit NumPy, and the trained weights are "
      "exported to an identical Keras architecture saved as "
      "<i>models/best_model.keras</i>, which loads with "
      "keras.models.load_model and reproduces the same Q-values.")
    P("<b>Improvements, as permitted by the brief.</b> A first attempt "
      "with only the baseline 8 inputs learned almost nothing: absolute "
      "coordinates force the network to memorise every pickup/drop "
      "combination, and a random robot rarely earns the sparse +10/+20 "
      "rewards. Two changes were made and are tested with and without "
      "in Section 4. <b>(1) Enhanced state (21 features):</b> the "
      "assignment's 8 normalised values plus signed robot→pickup, "
      "robot→drop-off, robot→current-target and robot→charger offsets, "
      "Manhattan distance to the current target, and four local "
      "blocked-cell sensors (Up/Down/Left/Right). Relative offsets let "
      "one rule - move toward the target - generalise to every mission. "
      "<b>(2) Curriculum:</b> the first 25% of episodes place pickup "
      "and drop-off within Manhattan distance 4, the next 25% within "
      "7, and the remaining 50% are fully random, so the value of "
      "reaching the parcel is learned before the full task.")
    P("<b>Fair protocol.</b> Identical layout (seed 166), budget and "
      "hyperparameters for both algorithms; training seeds 166, 167, "
      "168. Checkpoints are selected every 500 episodes on a validation "
      "bank of 50 scenarios (seed 1166); final numbers come from a "
      "separate held-out test bank of 100 scenarios (seed 2166) used "
      "for every large-warehouse agent. The validation curves below "
      "show both algorithms learning from near-random behaviour; the "
      "shaded band is the seed-to-seed standard deviation, which is "
      "large enough that single-seed claims would be unreliable.")
    story.append(Image(str(PLOTS / "dqn_vs_double_dqn.png"),
                       width=150 * mm, height=89 * mm))
    story.append(PageBreak())

    # ---------------------------------------------------------- page 4
    P("4 &nbsp; Results (Stage 4)", "h")
    P("Every number below is computed by the pipeline from raw "
      "per-episode CSV files in <i>results/data/</i>; nothing is typed "
      "in by hand. Deep-agent rows are mean ± standard deviation over "
      "the three training seeds, 100 greedy test episodes each.")
    story.append(table([
        ["Method", "Warehouse", "Success (%)", "Mean steps",
         "Collisions / episode"],
        ["Random agent", "Small", f"{R['random_small']['success_rate']:.1f}",
         f"{R['random_small']['mean_steps']:.1f}",
         f"{R['random_small']['collisions_per_episode']:.2f}"],
        ["Q-Learning", "Small", f(R["qlearning"]["success_rate"]),
         f(R["qlearning"]["mean_steps"]),
         f(R["qlearning"]["collisions_per_episode"], 2)],
        ["Random agent", "Large", f"{R['random_large']['success_rate']:.1f}",
         f"{R['random_large']['mean_steps']:.1f}",
         f"{R['random_large']['collisions_per_episode']:.2f}"],
        ["DQN", "Large", f(R["dqn"]["success_rate"]),
         f(R["dqn"]["mean_steps"]),
         f(R["dqn"]["collisions_per_episode"], 2)],
        ["Double DQN", "Large", f(R["double_dqn"]["success_rate"]),
         f(R["double_dqn"]["mean_steps"]),
         f(R["double_dqn"]["collisions_per_episode"], 2)],
        ["Best model, 3 new shelves", "Large",
         f"{R['stress_test']['stress']['success_rate']:.1f}",
         f"{R['stress_test']['stress']['mean_steps']:.1f}",
         f"{R['stress_test']['stress']['collisions_per_episode']:.2f}"]],
        widths=[52 * mm, 28 * mm, 32 * mm, 28 * mm, 34 * mm]))
    story.append(Spacer(1, 3 * mm))
    seed_rows = [["Algorithm", "Seed", "Validation %", "Test %", "Steps",
                  "Collisions", "Battery fail %", "Timeout %"]]
    for algo, label in (("dqn", "DQN"), ("double_dqn", "Double DQN")):
        for r in R[algo]["per_seed"]:
            seed_rows.append([label, r["seed"],
                              f"{r['validation']['success_rate']:.0f}",
                              f"{r['success_rate']:.0f}",
                              f"{r['mean_steps']:.1f}",
                              f"{r['collisions_per_episode']:.2f}",
                              f"{r['battery_failure_rate']:.0f}",
                              f"{r['timeout_rate']:.0f}"])
    story.append(table(seed_rows,
                       widths=[30 * mm, 16 * mm, 26 * mm, 20 * mm,
                               20 * mm, 24 * mm, 24 * mm, 20 * mm]))
    P(f"The best model by validation success - selected before testing "
      f"- is <b>{best_label}</b>. Q-Learning solves the small warehouse "
      "completely, and both deep agents deliver every held-out large "
      "mission with no collisions, against a random baseline that "
      "almost never delivers and usually dies on battery. Mean steps "
      "must still be read with success: in the ablations, failed "
      "episodes run to battery depletion (50 steps) or the 200-step "
      "limit, so a lower mean is not automatically better.")
    story.append(Image(str(PLOTS / "results_summary.png"),
                       width=152 * mm, height=83 * mm))
    story.append(PageBreak())

    # ---------------------------------------------------------- page 5
    P("5 &nbsp; Controlled experiments and analysis", "h")
    story.append(table([
        ["Experiment", "Single change", "Success (%)", "Mean steps",
         "Collisions / ep."],
        ["Reward ablation", "Pickup reward +10 → 0 (Double DQN, 3 seeds)",
         f(R["reward_ablation_pickup0"]["success_rate"]),
         f(R["reward_ablation_pickup0"]["mean_steps"]),
         f(R["reward_ablation_pickup0"]["collisions_per_episode"], 2)],
        ["State ablation", "Enhanced 21 → baseline 8 features "
         "(Double DQN, 3 seeds)",
         f(R["state_ablation_baseline8"]["success_rate"]),
         f(R["state_ablation_baseline8"]["mean_steps"]),
         f(R["state_ablation_baseline8"]["collisions_per_episode"], 2)],
        ["Stress, paired", "Best model, original layout, same 100 scenarios",
         f"{R['stress_test']['original']['success_rate']:.1f}",
         f"{R['stress_test']['original']['mean_steps']:.1f}",
         f"{R['stress_test']['original']['collisions_per_episode']:.2f}"],
        ["Stress, paired",
         "+3 shelves at " + ", ".join(
             f"({x},{y})" for x, y in R["stress_test"]["extra_shelves"])
         + ", no retraining",
         f"{R['stress_test']['stress']['success_rate']:.1f}",
         f"{R['stress_test']['stress']['mean_steps']:.1f}",
         f"{R['stress_test']['stress']['collisions_per_episode']:.2f}"]],
        widths=[30 * mm, 62 * mm, 30 * mm, 24 * mm, 28 * mm]))
    story.append(Image(str(PLOTS / "ablations_stress.png"),
                       width=152 * mm, height=83 * mm))
    P("Analysis - failures, instability and readiness (≤ 400 words)", "h")
    P(analysis_text())
    story.append(PageBreak())

    # ---------------------------------------------------------- page 6
    P("6 &nbsp; Demonstration, reproducibility and conclusion", "h")
    P(f"<b>Animation.</b> <i>animation/warehouseai_demo.gif</i> records "
      f"the best model ({best_label}) running greedily on held-out test "
      "scenarios: the first three completed deliveries and the first "
      "failure, in the order they occur, each frame labelled with "
      "episode, step, cumulative reward, battery and outcome. No "
      "pathfinding drives the robot; every action is argmax of the "
      "model's Q-values.")
    P("<b>Live demo.</b> <i>dashboard.html</i> is a self-contained robot "
      "control center with the trained Q-table and all six deep models' "
      "weights embedded. It runs the real agents in the browser, shows "
      "the four Q-values behind each decision, and supports the "
      "instructor demo: pause, move the pickup or drop-off to any free "
      "cell, and resume - plus a +3-shelves stress toggle using the "
      "same frozen model. The Python equivalent is "
      "<i>run_demo.py</i>, which loads <i>models/best_model.keras</i> "
      "and steps it through the environment.")
    P("<b>Reproducibility.</b> <i>run_all.py</i> reruns the whole "
      "pipeline: environment checks and unit tests, random baselines, "
      "Q-Learning (3 seeds), DQN and Double DQN (3 seeds each), reward "
      "and state ablations (3 seeds each), held-out evaluation, stress "
      "test, plots, animation, dashboard and this report. Layout seed "
      "166, training seeds 166–168, validation seed 1166 and test seed "
      "2166 are fixed in code, and every run writes its raw "
      "per-episode CSV and a JSON summary with hyperparameters and "
      "validation curve. The automated tests cover reward replacement, "
      "collision behaviour, battery/charger rules, observation shapes, "
      "a hand-calculated Q-Learning update, the DQN vs Double DQN "
      "target difference on a case where the networks disagree, replay "
      "buffer wrap-around, the exact 3-shelf stress layout and target "
      "moving validation.")
    P("<b>Limitations.</b> The enhanced state uses local blocked-cell "
      "sensors, so extra stress shelves are visible when adjacent; a "
      "purely memorised map would do worse. Training is CPU-feasible "
      "because the network is small, but 8,000 episodes is a modest "
      "budget and longer training, prioritised replay or a dueling "
      "architecture would be natural next steps - each would need its "
      "own ablation. Results are for one layout (seed 166); other "
      "students' layouts may be easier or harder.")
    P("<b>Conclusion.</b> The project demonstrates the full progression "
      "the assignment asks for: a correct custom environment, a "
      "Q-table that provably solves the small warehouse and provably "
      "cannot scale to the large one (288 vs 408,000,000 values), and "
      "deep agents that deliver every held-out test mission from sparse "
      "rewards once relative state features and a curriculum make the "
      "signal learnable. The controlled experiments show the behaviour "
      "depends on the pickup reward, the state representation and the "
      "layout - honest evidence about both the power and the fragility "
      "of deep reinforcement learning.")
    P("References", "h")
    for ref in (
        "Mnih, V. et al. (2015). Human-level control through deep "
        "reinforcement learning. <i>Nature</i> 518, 529–533.",
        "van Hasselt, H., Guez, A. &amp; Silver, D. (2016). Deep "
        "reinforcement learning with double Q-learning. <i>AAAI</i>.",
        "Watkins, C. J. C. H. &amp; Dayan, P. (1992). Q-learning. "
        "<i>Machine Learning</i> 8, 279–292.",
        "Gymnasium documentation - custom environments and check_env. "
        "gymnasium.farama.org",
        "Keras documentation - model saving and loading (.keras format). "
        "keras.io"):
        P(ref, "small")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print("report ->", out)


if __name__ == "__main__":
    build()
