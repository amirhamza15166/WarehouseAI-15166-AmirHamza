"""Run: python -m pytest tests -q   (from the project root)"""
import sys
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from agents import QLearningAgent, ReplayBuffer, bellman_targets, featurize  # noqa: E402
from warehouse_env import WarehouseEnv  # noqa: E402


@pytest.mark.parametrize("size,shelves,limit", [(6, 5, 100), (10, 15, 200)])
def test_check_env_and_layout(size, shelves, limit):
    env = WarehouseEnv(size=size, render_mode="rgb_array")
    check_env(env, skip_render_check=False)
    assert len(env.shelves) == shelves and env.max_steps == limit
    assert WarehouseEnv(size=size).shelves == env.shelves      # seed 166


def test_collision_and_step_rewards():
    env = WarehouseEnv(size=6)
    env.reset(seed=1)
    _, reward, *_ , info = env.step(2)                          # Left: wall
    assert reward == -5 and info["robot"] == (0, 0) and info["collision"]
    _, reward, *_ , info = env.step(3)                          # Right
    if not info["collision"]:
        assert reward == -1


def test_pickup_then_delivery_rewards_replace_step():
    env = WarehouseEnv(size=10)
    env.reset(options={"robot": (4, 0), "pickup": (5, 0), "drop": (6, 0)})
    # (shelves for seed 166 do not block row 0 at x=5,6)
    _, reward, terminated, _, info = env.step(3)
    assert reward == 10 and info["carrying"] and not terminated
    _, reward, terminated, _, info = env.step(3)
    assert reward == 20 and terminated and info["success"]


def test_battery_charger_and_depletion():
    env = WarehouseEnv(size=10)
    env.reset(options={"robot": (1, 8), "pickup": (5, 0), "drop": (9, 9)})
    env.battery_ticks = 1
    _, _, terminated, _, info = env.step(2)                     # onto charger
    assert not terminated and info["charged"] and info["battery"] == 1.0
    env.reset(options={"robot": (5, 0), "pickup": (6, 0), "drop": (9, 9)})
    env.battery_ticks = 1
    _, reward, terminated, _, info = env.step(3)
    assert reward == -20 and terminated and info["battery_empty"]


def test_observation_shapes_and_ranges():
    small, large = WarehouseEnv(size=6), WarehouseEnv(size=10)
    obs, _ = small.reset(seed=3)
    assert obs.shape == (3,)
    obs, _ = large.reset(seed=3)
    assert obs.shape == (8,) and np.all((0 <= obs) & (obs <= 1))


def test_q_learning_update_hand_calculated():
    agent = QLearningAgent(alpha=0.1, gamma=0.99)
    agent.q[1, 0, 0] = [0, 0, 0, 10]
    agent.update((0, 0, 0), 3, -1, (1, 0, 0), terminated=False)
    assert agent.q[0, 0, 0, 3] == pytest.approx(0.1 * (-1 + 0.99 * 10))
    agent.update((0, 0, 0), 3, 20, (1, 0, 0), terminated=True)
    assert agent.q[0, 0, 0, 3] == pytest.approx(
        0.89 + 0.1 * (20 - 0.89))                               # no bootstrap


def test_dqn_vs_double_dqn_targets():
    rewards, terminated = np.array([1.0]), np.array([False])
    online = np.array([[0.0, 5.0, 1.0, 2.0]])     # online picks action 1
    target = np.array([[9.0, 3.0, 1.0, 2.0]])     # target max is action 0
    assert bellman_targets(rewards, terminated, online, target,
                           double=False)[0] == pytest.approx(1 + 0.99 * 9)
    assert bellman_targets(rewards, terminated, online, target,
                           double=True)[0] == pytest.approx(1 + 0.99 * 3)
    assert bellman_targets(rewards, np.array([True]), online, target)[0] == 1


def test_replay_buffer_wraps():
    buf = ReplayBuffer(capacity=3, dim=8)
    for i in range(5):
        buf.add(np.zeros(8), i % 4, -1, np.ones(8), False)
    assert buf.size == 3
    states, *_ = buf.sample(np.random.default_rng(0), batch=4)
    assert states.shape == (4, 8)


def test_stress_layout_adds_exactly_three():
    from experiments import choose_extra_shelves
    extra = choose_extra_shelves()
    env = WarehouseEnv(size=10, extra_shelves=extra)
    assert len(extra) == 3 and len(env.shelves) == 18


def test_move_target_validation():
    env = WarehouseEnv(size=10)
    env.reset(options={"robot": (0, 0), "pickup": (5, 0), "drop": (9, 9)})
    env.set_target("drop", (9, 0))
    assert env.drop == (9, 0)
    with pytest.raises(ValueError):
        env.set_target("pickup", env.shelves[0])


def test_featurize_sensors_detect_shelves():
    env = WarehouseEnv(size=10)
    # Robot at (7,5): shelf at (6,5) must set the Left sensor, even
    # though the float32 observation stores 7/9 inexactly.
    obs = np.array([7/9, 5/9, 2/9, 6/9, 1/9, 5/9, 0.92, 0], dtype=np.float32)
    features = featurize(obs, env.shelves)
    assert len(features) == 21
    assert features[-4:] == pytest.approx([0, 0, 1, 0])  # U D L R
