"""WarehouseAI environment - CSC-342(L) Major Assignment.

Registration 15166  ->  seed S = 166 (last three digits).
Shelves are placed with seed S; training uses seeds S, S+1, S+2.

Rules (exactly as in the assignment brief)
-------------------------------------------
Small : 6x6, 5 shelves, fixed pickup/drop, no battery, 100 steps.
        State = (robot_x, robot_y, carrying).
Large : 10x10, 15 shelves, random pickup/drop each episode, battery
        starts at 1.0 and falls 0.02/step, one charger refills it,
        200 steps. State = 8 normalised values:
        [robot_x, robot_y, pickup_x, pickup_y, drop_x, drop_y,
         battery, carrying]   (coordinates divided by 9).
Actions: 0=Up, 1=Down, 2=Left, 3=Right.
Rewards (special rewards REPLACE the -1 step reward):
        step -1 | wall/shelf collision -5 (robot stays) |
        pickup +10 | delivery +20 (ends) | battery empty -20 (ends).

Documented convention for simultaneous events (brief is silent):
move/collide -> battery -0.02 -> charger refill on valid arrival ->
battery-empty check -> pickup/delivery -> step-limit truncation.
So reaching the charger on the step the battery would hit zero saves
the robot, and a true terminal event beats the step limit.
"""
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

ACTIONS = [(0, -1), (0, 1), (-1, 0), (1, 0)]          # Up Down Left Right
ACTION_NAMES = ["Up", "Down", "Left", "Right"]
REGISTRATION = "15166"
SEED = 166                                            # last three digits


def _connected(size, shelves):
    """True if every free cell is reachable from every other (BFS)."""
    blocked = set(shelves)
    free = [(x, y) for x in range(size) for y in range(size)
            if (x, y) not in blocked]
    seen, queue = {free[0]}, deque([free[0]])
    while queue:
        x, y = queue.popleft()
        for dx, dy in ACTIONS:
            nxt = (x + dx, y + dy)
            if (0 <= nxt[0] < size and 0 <= nxt[1] < size
                    and nxt not in blocked and nxt not in seen):
                seen.add(nxt)
                queue.append(nxt)
    return len(seen) == len(free)


def generate_shelves(size, count, seed, reserved):
    """Place `count` shelves with a seeded RNG; reject disconnected maps."""
    rng = np.random.default_rng(seed)
    candidates = [(x, y) for x in range(size) for y in range(size)
                  if (x, y) not in reserved]
    for _ in range(10_000):
        idx = rng.choice(len(candidates), size=count, replace=False)
        shelves = sorted(candidates[i] for i in idx)
        if _connected(size, shelves):
            return shelves
    raise RuntimeError("Could not generate a connected layout")


class WarehouseEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 6}

    def __init__(self, size=10, seed=SEED, pickup_reward=10.0,
                 extra_shelves=(), render_mode=None):
        super().__init__()
        assert size in (6, 10), "size must be 6 (small) or 10 (large)"
        self.size, self.seed = size, seed
        self.pickup_reward = float(pickup_reward)
        self.render_mode = render_mode
        self.max_steps = 100 if size == 6 else 200
        self.start = (0, 0)
        self.fixed_pickup, self.fixed_drop = (5, 0), (5, 5)
        self.charger = None if size == 6 else (0, 8)
        reserved = {self.start}
        reserved |= ({self.fixed_pickup, self.fixed_drop} if size == 6
                     else {self.charger})
        self.base_shelves = generate_shelves(
            size, 5 if size == 6 else 15, seed, reserved)
        extra = [tuple(map(int, s)) for s in extra_shelves]
        assert len(set(extra)) == len(extra)
        for cell in extra:
            assert cell not in self.base_shelves and cell not in reserved
            assert 0 <= cell[0] < size and 0 <= cell[1] < size
        self.extra_shelves = extra
        self.shelves = sorted(self.base_shelves + extra)
        assert _connected(size, self.shelves), "layout must stay connected"
        self.action_space = spaces.Discrete(4)
        self.observation_space = (
            spaces.MultiDiscrete([6, 6, 2]) if size == 6 else
            spaces.Box(0.0, 1.0, shape=(8,), dtype=np.float32))
        self.robot = self.pickup = self.drop = None
        self.carrying, self.battery_ticks, self.steps = False, 50, 0
        self.done = True

    # ------------------------------------------------------------- helpers
    @property
    def battery(self):
        return None if self.size == 6 else self.battery_ticks / 50.0

    def free_cells(self, exclude_charger=True):
        blocked = set(self.shelves)
        if exclude_charger and self.charger:
            blocked.add(self.charger)
        return [(x, y) for x in range(self.size) for y in range(self.size)
                if (x, y) not in blocked]

    def _obs(self):
        if self.size == 6:
            return np.array([self.robot[0], self.robot[1],
                             int(self.carrying)], dtype=np.int64)
        d = self.size - 1
        return np.array([self.robot[0] / d, self.robot[1] / d,
                         self.pickup[0] / d, self.pickup[1] / d,
                         self.drop[0] / d, self.drop[1] / d,
                         self.battery, float(self.carrying)],
                        dtype=np.float32)

    def _info(self, **kw):
        info = {"robot": self.robot, "pickup": self.pickup,
                "drop": self.drop, "charger": self.charger,
                "carrying": self.carrying, "battery": self.battery,
                "steps": self.steps, "collision": False,
                "picked_up": False, "delivered": False, "charged": False,
                "battery_empty": False, "success": False}
        info.update(kw)
        return info

    def layout_dict(self):
        return {"size": self.size, "seed": self.seed,
                "shelves": [list(s) for s in self.shelves],
                "base_shelves": [list(s) for s in self.base_shelves],
                "extra_shelves": [list(s) for s in self.extra_shelves],
                "charger": list(self.charger) if self.charger else None,
                "start": list(self.start),
                "fixed_pickup": list(self.fixed_pickup) if self.size == 6 else None,
                "fixed_drop": list(self.fixed_drop) if self.size == 6 else None}

    def set_target(self, kind, cell):
        """Live-demo edit: move pickup (before collection) or drop cell."""
        cell = tuple(map(int, cell))
        if self.size == 6:
            raise ValueError("Small warehouse targets are fixed (Q-table "
                             "state has no target coordinates)")
        if not (0 <= cell[0] < self.size and 0 <= cell[1] < self.size):
            raise ValueError("cell outside grid")
        if cell in self.shelves or cell == self.charger or cell == self.robot:
            raise ValueError("cell is not a free cell")
        if kind == "pickup":
            if self.carrying:
                raise ValueError("parcel already collected")
            if cell == self.drop:
                raise ValueError("pickup and drop must differ")
            self.pickup = cell
        elif kind == "drop":
            if cell == self.pickup:
                raise ValueError("pickup and drop must differ")
            self.drop = cell
        else:
            raise ValueError("kind must be 'pickup' or 'drop'")
        return self._obs(), self._info()

    # ------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.steps, self.carrying, self.battery_ticks = 0, False, 50
        self.done = False
        if self.size == 6:
            self.robot = tuple(options.get("robot", self.start))
            self.pickup, self.drop = self.fixed_pickup, self.fixed_drop
        elif all(k in options for k in ("robot", "pickup", "drop")):
            self.robot = tuple(options["robot"])
            self.pickup = tuple(options["pickup"])
            self.drop = tuple(options["drop"])
            cells = [self.robot, self.pickup, self.drop]
            assert len(set(cells)) == 3
            assert all(c in self.free_cells() for c in cells), cells
        else:
            free = self.free_cells()
            idx = self.np_random.choice(len(free), size=3, replace=False)
            self.robot, self.pickup, self.drop = (free[i] for i in idx)
        return self._obs(), self._info()

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode finished; call reset() first")
        action = int(action)
        assert self.action_space.contains(action), f"bad action {action}"
        self.steps += 1
        dx, dy = ACTIONS[action]
        nxt = (self.robot[0] + dx, self.robot[1] + dy)
        collision = not (0 <= nxt[0] < self.size and 0 <= nxt[1] < self.size) \
            or nxt in self.shelves
        reward = -5.0 if collision else -1.0
        if not collision:
            self.robot = nxt
        charged = picked = delivered = empty = False
        if self.size == 10:
            self.battery_ticks -= 1                    # -0.02 per step
            if not collision and self.robot == self.charger:
                self.battery_ticks, charged = 50, True
            if self.battery_ticks <= 0:
                empty, reward = True, -20.0
        terminated = truncated = False
        if empty:
            terminated = True
        elif not self.carrying and self.robot == self.pickup:
            self.carrying, picked, reward = True, True, self.pickup_reward
        elif self.carrying and self.robot == self.drop:
            delivered, reward, terminated = True, 20.0, True
        if not terminated and self.steps >= self.max_steps:
            truncated = True
        self.done = terminated or truncated
        return (self._obs(), reward, terminated, truncated,
                self._info(collision=collision, picked_up=picked,
                           delivered=delivered, charged=charged,
                           battery_empty=empty, success=delivered))

    # -------------------------------------------------------------- render
    def render(self):
        if self.render_mode == "human":
            grid = [["." for _ in range(self.size)] for _ in range(self.size)]
            for x, y in self.shelves:
                grid[y][x] = "#"
            if self.charger:
                grid[self.charger[1]][self.charger[0]] = "C"
            grid[self.drop[1]][self.drop[0]] = "D"
            if not self.carrying:
                grid[self.pickup[1]][self.pickup[0]] = "P"
            grid[self.robot[1]][self.robot[0]] = "R"
            print("\n".join(" ".join(r) for r in grid),
                  f"\nstep={self.steps} carrying={self.carrying} "
                  f"battery={self.battery}")
            return None
        cell, n = 48, self.size
        img = np.full((n * cell, n * cell, 3), 244, dtype=np.uint8)
        colours = {"shelf": (89, 107, 118), "pickup": (219, 148, 55),
                    "drop": (40, 121, 189), "charger": (128, 189, 104),
                    "robot": (8, 127, 113), "parcel": (232, 166, 76)}
        def paint(pos, colour, pad=2):
            x, y = pos
            img[y * cell + pad:(y + 1) * cell - pad,
                x * cell + pad:(x + 1) * cell - pad] = colour
        for y in range(n):
            for x in range(n):
                paint((x, y), (255, 255, 255))
        for s in self.shelves:
            paint(s, colours["shelf"])
        if self.charger:
            paint(self.charger, colours["charger"], 7)
        paint(self.drop, colours["drop"], 7)
        if not self.carrying:
            paint(self.pickup, colours["pickup"], 7)
        paint(self.robot, colours["robot"], 5)
        if self.carrying:
            paint(self.robot, colours["parcel"], 16)
        return img
