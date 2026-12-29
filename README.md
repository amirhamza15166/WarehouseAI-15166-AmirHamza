# WarehouseAI - Smart Warehouse Delivery Robot

**CSC-342(L) Major Semester Assignment · Artificial Neural Networks & Deep Learning · CLO-4**
**Student:** AMIR HAMZA · **Student ID:** 15166 · **Layout seed S = 166** (last three digits) · **Training seeds:** 166, 167, 168
City University of Science and Information Technology, Peshawar · Instructor: Muhammad Salman

A simulated autonomous robot learns to collect parcels and deliver them in a
warehouse while avoiding shelves and managing battery charge - progressing from
a tabular Q-table (small 6×6 warehouse) to DQN and Double DQN (large 10×10
warehouse), with controlled reward/state ablations and a +3-shelves stress test.

## Quick start (see it working in 1 minute)

1. **Open `dashboard.html`** in any browser - no server or internet needed.
   It embeds the real trained Q-table and all six deep models' weights and runs
   them live: run/pause/step missions, inspect the four Q-values behind every
   decision, move the pickup/drop-off (instructor demo), toggle the +3-shelves
   stress layout, and read the measured results and training curves.
2. **Watch `animation/warehouseai_demo.gif`** - the best model completing three
   deliveries and one failure on held-out scenarios.
3. **Read `report/WarehouseAI_Report_15166_AMIR_HAMZA.pdf`** (6 pages).

## Run the Python project

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt

python run_demo.py                 # load models/best_model.keras, run 5 live episodes
python -m pytest tests -q          # environment + algorithm tests (incl. check_env)
python run_all.py --quick          # smoke-test the full pipeline with tiny budgets
python run_all.py                  # retrain everything from scratch (CPU, ~30–60 min)
```

Individual stages (each writes raw CSV/JSON to `results/data/`):

```bash
python src/experiments.py --task qlearning       --seed 166
python src/experiments.py --task dqn             --seed 166
python src/experiments.py --task double_dqn      --seed 166
python src/experiments.py --task reward_ablation --seed 166   # pickup +10 -> 0
python src/experiments.py --task state_ablation  --seed 166   # 21 -> 8 features
python src/experiments.py --task final_evaluation             # test table + stress
python src/make_outputs.py     # plots, GIF, dashboard.html, best_model.keras
python src/make_report.py      # PDF report
```

## What is implemented (assignment traceability)

| Stage | Requirement | Where |
|---|---|---|
| 1 (2) | Custom `gymnasium.Env`, exact rules, `check_env`, rendering | `src/warehouse_env.py`, `tests/` |
| 2 (2) | Own Q-Learning, learning curve, policy before/after pickup, 100 greedy episodes, Q-table size for both warehouses | `src/agents.py`, `results/plots/qlearning_*.png`, report §2 |
| 3 (3) | DQN with replay + target network, normalised inputs, Double DQN, 3-seed comparison; state improvement described and ablated | `src/agents.py`, `src/experiments.py`, report §3 |
| 4 (1.5) | One reward change, +3 shelves without retraining, results table, ≤400-word analysis | `results/data/final_results.json`, report §4–5 |
| 5 (1.5) | GIF with ≥3 deliveries + 1 failure, live model demo with movable pickup/drop | `animation/`, `dashboard.html`, `run_demo.py` |

## Environment rules (exact)

- **Small:** 6×6, 5 shelves, fixed pickup (5,0) / drop-off (5,5), no battery,
  100 steps, state = (robot x, robot y, carrying).
- **Large:** 10×10, 15 shelves, random pickup/drop-off each episode, battery
  1.0 falling 0.02/step, charger at (0,8) refills, 200 steps, state = 8
  normalised values (robot, pickup, drop-off coordinates, battery, carrying).
- **Actions:** Up / Down / Left / Right. **Rewards replace the −1 step reward:**
  collision −5 (robot stays), pickup +10, delivery +20 (ends), battery
  empty −20 (ends). Shelves are placed with seed 166 and BFS-checked so every
  free cell - hence pickup, drop-off and charger - is reachable.

## Method in brief

- **Q-Learning:** own NumPy implementation, α=0.1, γ=0.99, ε 1.0→0.05,
  5,000 episodes/seed. Q-table: 288 values (small) vs 408,000,000 (large).
- **DQN / Double DQN:** 21→128→128→4 network, replay buffer 50,000, target
  network, Huber loss, Adam, γ=0.95, ε 1.0→0.05, 8,000 episodes/seed. The two
  algorithms differ only in the Bellman target. Gradients are explicit NumPy;
  trained weights are exported to an identical Keras model
  (`models/best_model.keras`, loads with `keras.models.load_model`).
- **Stage-3 improvements:** (1) enhanced 21-feature state (the assignment's 8
  values + relative target/charger offsets, target distance, 4 local
  blocked-cell sensors); (2) curriculum - targets start within Manhattan
  distance 4, then 7, then fully random. Both are ablated.
- **Fair protocol:** same layout/budget/hyperparameters; checkpoints selected
  on a validation bank (seed 1166); final numbers on a held-out test bank
  (seed 2166), 100 greedy episodes per agent; mean ± std over seeds 166–168.

## Project structure

```
dashboard.html                  live control center (real embedded weights)
run_demo.py / run_all.py        live Keras demo / full pipeline
src/warehouse_env.py            Gymnasium environment (both warehouses)
src/agents.py                   Q-Learning, DQN, Double DQN, replay, Keras export
src/experiments.py              training, evaluation, ablations, stress test
src/make_outputs.py             plots, GIF, dashboard generation
src/make_report.py              6-page PDF report generation
tests/test_warehouse.py         rule/algorithm tests incl. check_env
models/                         q_table.npy, best_model.keras, per-seed weights
results/data/                   raw per-episode CSVs + final_results.json
results/plots/                  learning curves, policy maps, result charts
animation/                      demonstration GIF
report/                         PDF report
```

## Notes

- No lab code was reused; all implementations are original.
- Every reported number is generated from the raw CSV/JSON in `results/data/`.
- The dashboard and GIF run the saved trained weights - there is no hidden
  pathfinding (BFS is used only to validate layout connectivity).

## Measured results (held-out test set, 100 greedy episodes per agent)

| Method | Warehouse | Success rate (%) | Mean steps | Collisions / episode |
|---|---|---:|---:|---:|
| Random agent | Small | 7.0 | 97.9 | 35.47 |
| Q-Learning | Small | 100.0 ± 0.0 | 12.0 | 0.00 |
| Random agent | Large | 3.0 | 58.3 | 14.53 |
| DQN | Large | 100.0 ± 0.0 | 14.6 | 0.00 |
| Double DQN | Large | 100.0 ± 0.0 | 14.5 | 0.00 |
| Best model (DQN seed 168), 3 new shelves | Large | 79.0 | 22.7 | 0.76 |

Controlled experiments: reward ablation (pickup +10 → 0) 100.0% success;
state ablation (enhanced 21 → baseline 8 features) 18.3 ± 4.2% success;
paired stress test 100.0% → 79.0% (−21.0 points, no retraining).
Full per-seed data: `results/data/final_results.json`.
