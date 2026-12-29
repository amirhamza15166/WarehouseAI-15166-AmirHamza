"""Agents written from scratch: tabular Q-Learning, DQN and Double DQN.

The deep agents use an own NumPy MLP (8 -> 128 -> 128 -> 4, ReLU hidden
layers, linear Q-value outputs) with experience replay, a target
network, Huber loss and Adam - every gradient below is explicit, which
makes the implementation easy to explain in the viva. The trained
weights are exported to an identical Keras architecture and saved as a
standard `.keras` file (see `save_keras` / `load_keras_weights`), so
the submitted best model loads with `keras.models.load_model(...)`.
"""
import copy

import numpy as np

ACTION_NAMES = ["Up", "Down", "Left", "Right"]


# ---------------------------------------------------------------- Q-table
class QLearningAgent:
    """Tabular Q-learning for the small warehouse: Q[x, y, carrying, a]."""

    def __init__(self, seed=166, alpha=0.1, gamma=0.99,
                 eps_start=1.0, eps_min=0.05, eps_decay=0.995):
        self.q = np.zeros((6, 6, 2, 4), dtype=np.float64)
        self.alpha, self.gamma = alpha, gamma
        self.epsilon, self.eps_min, self.eps_decay = eps_start, eps_min, eps_decay
        self.rng = np.random.default_rng(seed)

    def act(self, state, greedy=False):
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(4))
        return int(np.argmax(self.q[tuple(state)]))   # ties -> lowest index

    def update(self, state, action, reward, next_state, terminated):
        s, ns = tuple(state), tuple(next_state)
        target = reward if terminated else \
            reward + self.gamma * float(np.max(self.q[ns]))
        self.q[s + (action,)] += self.alpha * (target - self.q[s + (action,)])
        return target

    def decay_epsilon(self):
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)


def train_q_learning(env, episodes=5000, seed=166):
    agent = QLearningAgent(seed=seed)
    history = []
    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        total, collisions, success, steps = 0.0, 0, False, 0
        while True:
            action = agent.act(state)
            nxt, reward, terminated, truncated, info = env.step(action)
            agent.update(state, action, reward, nxt, terminated)
            state, total, steps = nxt, total + reward, steps + 1
            collisions += info["collision"]
            success = info["success"]
            if terminated or truncated:
                break
        agent.decay_epsilon()
        history.append({"episode": ep + 1, "reward": total, "steps": steps,
                        "collisions": collisions, "success": int(success),
                        "epsilon": agent.epsilon})
    return agent, history


# --------------------------------------------------------------- deep agent
class MLP:
    """8 -> 128 -> 128 -> 4 Q-network with manual back-propagation."""

    def __init__(self, rng, in_dim=8, hidden=128, out_dim=4):
        def he(fan_in, fan_out):
            return rng.normal(0, np.sqrt(2.0 / fan_in),
                              (fan_in, fan_out)).astype(np.float64)
        self.W = [he(in_dim, hidden), he(hidden, hidden),
                  rng.normal(0, 0.01, (hidden, out_dim))]
        self.b = [np.zeros(hidden), np.zeros(hidden), np.zeros(out_dim)]
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    def forward(self, x, cache=False):
        h1 = np.maximum(0, x @ self.W[0] + self.b[0])
        h2 = np.maximum(0, h1 @ self.W[1] + self.b[1])
        out = h2 @ self.W[2] + self.b[2]
        return (out, (x, h1, h2)) if cache else out

    def q_values(self, state):
        return self.forward(np.asarray(state, dtype=np.float64)[None])[0]

    def train_batch(self, states, actions, targets, lr=5e-4):
        """One Huber-loss Adam step on the selected actions only."""
        out, (x, h1, h2) = self.forward(states, cache=True)
        n = len(states)
        pred = out[np.arange(n), actions]
        err = pred - targets
        loss = float(np.mean(np.where(np.abs(err) <= 1, 0.5 * err ** 2,
                                      np.abs(err) - 0.5)))
        d_pred = np.clip(err, -1, 1) / n                    # Huber gradient
        d_out = np.zeros_like(out)
        d_out[np.arange(n), actions] = d_pred
        dW2, db2 = h2.T @ d_out, d_out.sum(0)
        dh2 = (d_out @ self.W[2].T) * (h2 > 0)
        dW1, db1 = h1.T @ dh2, dh2.sum(0)
        dh1 = (dh2 @ self.W[1].T) * (h1 > 0)
        dW0, db0 = x.T @ dh1, dh1.sum(0)
        self.t += 1
        for params, grads, ms, vs in (
                (self.W, [dW0, dW1, dW2], self.mW, self.vW),
                (self.b, [db0, db1, db2], self.mb, self.vb)):
            for i, g in enumerate(grads):
                ms[i] = 0.9 * ms[i] + 0.1 * g
                vs[i] = 0.999 * vs[i] + 0.001 * g ** 2
                m_hat = ms[i] / (1 - 0.9 ** self.t)
                v_hat = vs[i] / (1 - 0.999 ** self.t)
                params[i] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        return loss

    def get_weights(self):
        return [w.copy() for w in self.W] + [b.copy() for b in self.b]

    def set_weights(self, weights):
        self.W = [np.array(w, dtype=np.float64) for w in weights[:3]]
        self.b = [np.array(b, dtype=np.float64) for b in weights[3:]]


def featurize(obs, shelves, charger=(0, 8), mode="enhanced"):
    """Agent input. 'baseline' = the assignment's 8 values unchanged.
    'enhanced' (the Stage-3 improvement, ablated in the report) keeps
    those 8 and adds 13: signed robot->pickup and robot->drop offsets,
    robot->current-target offset + Manhattan distance, robot->charger
    offset, and 4 local blocked-cell sensors (Up/Down/Left/Right).
    Relative offsets let one rule ("move toward the target") generalise
    to every pickup/drop pair instead of memorising absolute cells."""
    obs = np.asarray(obs, dtype=np.float64)
    if mode == "baseline":
        return obs
    # Round: float32 coordinates like 7/9*9 are not exact integers,
    # and unrounded values silently break the shelf-sensor lookup.
    rx, ry = round(obs[0] * 9), round(obs[1] * 9)
    px, py = round(obs[2] * 9), round(obs[3] * 9)
    dx, dy = round(obs[4] * 9), round(obs[5] * 9)
    carrying = obs[7] > 0.5
    tx, ty = (dx, dy) if carrying else (px, py)
    blocked = set(map(tuple, shelves))
    sensors = [1.0 if (rx + ax, ry + ay) in blocked or
               not (0 <= rx + ax < 10 and 0 <= ry + ay < 10) else 0.0
               for ax, ay in [(0, -1), (0, 1), (-1, 0), (1, 0)]]
    extra = [(px - rx) / 9, (py - ry) / 9, (dx - rx) / 9, (dy - ry) / 9,
             (tx - rx) / 9, (ty - ry) / 9,
             (abs(tx - rx) + abs(ty - ry)) / 18,
             (charger[0] - rx) / 9, (charger[1] - ry) / 9] + sensors
    return np.concatenate([obs, extra])          # 21 values, in [-1, 1]


class ReplayBuffer:
    def __init__(self, capacity=50_000, dim=21):
        self.capacity, self.size, self.pos = capacity, 0, 0
        self.states = np.zeros((capacity, dim), np.float32)
        self.next_states = np.zeros((capacity, dim), np.float32)
        self.actions = np.zeros(capacity, np.int64)
        self.rewards = np.zeros(capacity, np.float64)
        self.terminated = np.zeros(capacity, bool)

    def add(self, s, a, r, ns, terminated):
        i = self.pos
        self.states[i], self.next_states[i] = s, ns
        self.actions[i], self.rewards[i] = a, r
        self.terminated[i] = terminated
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, rng, batch=64):
        idx = rng.integers(0, self.size, batch)
        return (self.states[idx].astype(np.float64), self.actions[idx],
                self.rewards[idx],
                self.next_states[idx].astype(np.float64),
                self.terminated[idx])


def bellman_targets(rewards, terminated, next_online_q, next_target_q,
                    gamma=0.99, double=False):
    """DQN: max over target net. Double DQN: online net picks the action,
    target net values it - this reduces overestimation bias."""
    if double:
        best = np.argmax(next_online_q, axis=1)
        nxt = next_target_q[np.arange(len(best)), best]
    else:
        nxt = np.max(next_target_q, axis=1)
    return rewards + gamma * (1.0 - terminated.astype(np.float64)) * nxt


class DQNAgent:
    def __init__(self, seed=166, double=False, lr=1e-3, gamma=0.99, in_dim=21):
        self.double, self.lr, self.gamma = double, lr, gamma
        self.rng = np.random.default_rng(seed)
        self.online = MLP(self.rng, in_dim=in_dim)
        self.target = MLP(np.random.default_rng(0), in_dim=in_dim)
        self.target.set_weights(self.online.get_weights())
        self.buffer = ReplayBuffer(dim=in_dim)
        self.updates = 0

    def act(self, state, epsilon=0.0):
        if self.rng.random() < epsilon:
            return int(self.rng.integers(4))
        return int(np.argmax(self.online.q_values(state)))

    def learn(self, batch=64):
        s, a, r, ns, term = self.buffer.sample(self.rng, batch)
        targets = bellman_targets(r, term, self.online.forward(ns),
                                  self.target.forward(ns),
                                  self.gamma, self.double)
        self.updates += 1
        return self.online.train_batch(s, a, targets, self.lr)

    def sync_target(self):
        self.target.set_weights(self.online.get_weights())


# ------------------------------------------------------------ Keras export
def save_keras(weights, path):
    """Save the identical input-128-128-4 network as a standard .keras file."""
    import keras
    model = keras.Sequential([
        keras.layers.Input(shape=(int(weights[0].shape[0]),), name="state"),
        keras.layers.Dense(128, activation="relu", name="hidden_1"),
        keras.layers.Dense(128, activation="relu", name="hidden_2"),
        keras.layers.Dense(4, activation="linear", name="q_values")])
    model.set_weights([np.asarray(w, dtype=np.float32)
                       for w in (weights[0], weights[3], weights[1],
                                 weights[4], weights[2], weights[5])])
    model.save(path)
    return model


def load_keras_weights(path):
    import keras
    w = keras.models.load_model(path).get_weights()
    return [w[0], w[2], w[4], w[1], w[3], w[5]]


def weights_to_jsonable(weights):
    return [[[round(float(v), 6) for v in row] for row in np.atleast_2d(w)]
            if np.asarray(w).ndim == 2 else
            [round(float(v), 6) for v in w] for w in weights]
