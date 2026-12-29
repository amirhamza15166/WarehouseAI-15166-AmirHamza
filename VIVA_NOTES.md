# Viva preparation - WarehouseAI (AMIR HAMZA, 15166)

## 30-second summary
"I built a Gymnasium warehouse simulator with seed 166 from my registration
number. On the small 6×6 warehouse, tabular Q-Learning learns a perfect policy.
On the large 10×10 warehouse with random targets and battery, I trained DQN and
Double DQN over seeds 166, 167, 168 with replay and a target network, compared
them fairly on held-out scenarios, then ran a reward ablation, a state
ablation and a +3-shelves stress test without retraining. The dashboard and
GIF run the actual saved weights - every action is argmax of the model's
Q-values."

## Likely questions

**Why seed 166?** Last three digits of registration 15166. It places the
shelves; training uses 166, 167, 168. BFS guarantees every free cell is
reachable, so pickup/drop-off/charger can never be walled off.

**Q-table size?** Small: 6×6×2×4 = 288. Large: robot/pickup/drop-off 100 cells
each × 51 battery levels × 2 carrying × 4 actions = 408,000,000 values
(≈1.63 GB float32) - and most states would never be visited, so the table
cannot generalise. That motivates the neural network.

**Q-Learning update?** Q(s,a) += α[r + γ·max Q(s′,a′) − Q(s,a)], α=0.1,
γ=0.99, ε-greedy 1.0→0.05. No bootstrap on terminal states; time-limit
truncation still bootstraps because the limit is external to the task.

**Why replay buffer?** Consecutive transitions are highly correlated and
rare successes (+10/+20) would be forgotten. Replay stores 50,000 transitions
and samples random batches of 64, breaking correlation and reusing rare
experience.

**Why target network?** If the same network produces the target and is updated
toward it, the target moves every step and learning can diverge. A frozen
copy, synced every 500 steps, gives a stable regression target.

**DQN vs Double DQN?** DQN: r + γ·max_a Q_target(s′,a) - the max over noisy
estimates is biased upward (overestimation). Double DQN: the online network
picks argmax_a Q_online(s′,a), the target network values that action.
Everything else - layout, budget, hyperparameters, seeds - is identical, so
the comparison is fair. Double DQN is not guaranteed to win every seed.

**What are the 21 features?** The assignment's 8 normalised values plus
relative robot→pickup/drop-off/target/charger offsets, Manhattan distance to
the current target, and 4 local blocked-cell sensors. My first baseline-8
attempt learned almost nothing; the state ablation quantifies the difference.

**Why curriculum?** A random robot almost never collects and delivers in the
full 10×10 warehouse, so the +10/+20 signal is too sparse. Targets start
within distance 4, then 7, then fully random. The final 50% of training and
all evaluation use the full task.

**Reward ablation result?** Pickup +10 → 0 removes the intermediate progress
signal; see the results table for the measured change. Return alone is not
comparable across reward designs, so success/steps/collisions are compared.

**Stress test?** Best model frozen, exactly 3 shelves added, same 100 paired
scenarios on both layouts. The success drop is attributable to the shelves.
Local blocked-cell sensors mean new shelves are visible when adjacent.

**Why does it fail?** Battery allows 50 uncharged actions, so looping or
colliding ends in −20. Failures split between battery depletion and timeout.
Seed variance is large, hence mean ± std over 3 seeds.

**Ready for a real warehouse?** No. Perfect localisation, static shelves, no
people, no safety layer. A real robot needs sensing, motion control and
independent fail-safes.

**Live demo script:** open `dashboard.html` → Run mission (best model) →
point at Q-value inspector → pause → Move drop-off → click a free cell →
resume → toggle +3 shelves → switch warehouse to Small → Q-Learning policy.
Fallback: `python run_demo.py`.
