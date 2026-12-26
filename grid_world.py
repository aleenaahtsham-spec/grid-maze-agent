"""
Module 1: Custom Gymnasium Grid Environment
=============================================
A configurable NxN maze environment for reinforcement learning.

Features:
- Discrete action space: UP, DOWN, LEFT, RIGHT (4 actions)
- Static wall obstacles loaded from a maze layout
- Optional dynamic obstacles that move each step (for Week 4 evaluation)
- Step-based reward shaping (goal reward, step penalty, wall-collision penalty)
- Simple matplotlib-based rendering for visualization

This environment follows the Gymnasium API: reset(), step(), render().
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


# Action encoding
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTION_DELTAS = {
    UP: (-1, 0),
    DOWN: (1, 0),
    LEFT: (0, -1),
    RIGHT: (0, 1),
}
ACTION_NAMES = {UP: "UP", DOWN: "DOWN", LEFT: "LEFT", RIGHT: "RIGHT"}


# Default 8x8 maze. 0 = free cell, 1 = wall.
DEFAULT_MAZE = np.array([
    [0, 0, 0, 0, 0, 1, 0, 0],
    [0, 1, 1, 0, 0, 1, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 1],
    [0, 1, 0, 1, 1, 1, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 1],
    [1, 1, 0, 1, 0, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 1, 0],
    [0, 1, 1, 1, 0, 0, 0, 0],
], dtype=np.int8)


class GridWorldMazeEnv(gym.Env):
    """Custom maze environment compatible with the Gymnasium API."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(
        self,
        maze: np.ndarray = None,
        start=(0, 0),
        goal=None,
        max_steps: int = 200,
        step_penalty: float = -0.01,
        wall_penalty: float = -0.5,
        goal_reward: float = 10.0,
        n_dynamic_obstacles: int = 0,
        render_mode: str = None,
    ):
        super().__init__()
        self.maze = maze.copy() if maze is not None else DEFAULT_MAZE.copy()
        self.n_rows, self.n_cols = self.maze.shape
        self.start = start
        self.goal = goal if goal is not None else (self.n_rows - 1, self.n_cols - 1)

        self.max_steps = max_steps
        self.step_penalty = step_penalty
        self.wall_penalty = wall_penalty
        self.goal_reward = goal_reward
        self.n_dynamic_obstacles = n_dynamic_obstacles
        self.render_mode = render_mode

        # Action space: 4 discrete moves
        self.action_space = spaces.Discrete(4)

        # Observation: flattened (row, col) position, normalized
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(2,), dtype=np.float32
        )

        self._agent_pos = None
        self._steps = 0
        self._dynamic_obstacles = []
        self._fig = None

    # ------------------------------------------------------------------
    def _obs(self):
        return np.array(
            [self._agent_pos[0] / (self.n_rows - 1), self._agent_pos[1] / (self.n_cols - 1)],
            dtype=np.float32,
        )

    def _in_bounds(self, pos):
        r, c = pos
        return 0 <= r < self.n_rows and 0 <= c < self.n_cols

    def _is_wall(self, pos):
        r, c = pos
        return self.maze[r, c] == 1

    def _random_free_cell(self, rng, forbidden):
        while True:
            r = rng.integers(0, self.n_rows)
            c = rng.integers(0, self.n_cols)
            if self.maze[r, c] == 0 and (r, c) not in forbidden:
                return (r, c)

    def _spawn_dynamic_obstacles(self):
        rng = np.random.default_rng()
        forbidden = {self.start, self.goal}
        self._dynamic_obstacles = [
            self._random_free_cell(rng, forbidden) for _ in range(self.n_dynamic_obstacles)
        ]

    def _move_dynamic_obstacles(self):
        rng = np.random.default_rng()
        new_positions = []
        for (r, c) in self._dynamic_obstacles:
            candidates = [(r, c)]
            for dr, dc in ACTION_DELTAS.values():
                nr, nc = r + dr, c + dc
                if self._in_bounds((nr, nc)) and not self._is_wall((nr, nc)):
                    candidates.append((nr, nc))
            new_positions.append(tuple(candidates[rng.integers(0, len(candidates))]))
        self._dynamic_obstacles = new_positions

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._agent_pos = self.start
        self._steps = 0
        if self.n_dynamic_obstacles > 0:
            self._spawn_dynamic_obstacles()
        return self._obs(), {"agent_pos": self._agent_pos}

    def step(self, action: int):
        assert self.action_space.contains(action)
        self._steps += 1

        dr, dc = ACTION_DELTAS[action]
        new_pos = (self._agent_pos[0] + dr, self._agent_pos[1] + dc)

        reward = self.step_penalty
        terminated = False
        truncated = False

        if not self._in_bounds(new_pos) or self._is_wall(new_pos):
            # Invalid move: stay in place, incur wall penalty
            reward += self.wall_penalty
        else:
            self._agent_pos = new_pos

        if self.n_dynamic_obstacles > 0:
            self._move_dynamic_obstacles()
            if self._agent_pos in self._dynamic_obstacles:
                reward += self.wall_penalty * 2
                terminated = True

        if self._agent_pos == self.goal:
            reward += self.goal_reward
            terminated = True

        if self._steps >= self.max_steps:
            truncated = True

        info = {"agent_pos": self._agent_pos, "steps": self._steps}
        return self._obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------
    def render(self):
        grid = self.maze.astype(float).copy()
        canvas = np.ones((self.n_rows, self.n_cols, 3))
        canvas[grid == 1] = [0.15, 0.15, 0.15]      # walls: dark
        gr, gc = self.goal
        canvas[gr, gc] = [0.2, 0.8, 0.2]            # goal: green
        for (orr, occ) in self._dynamic_obstacles:
            canvas[orr, occ] = [0.9, 0.5, 0.1]      # dynamic obstacle: orange
        ar, ac = self._agent_pos
        canvas[ar, ac] = [0.2, 0.4, 0.9]            # agent: blue

        if self.render_mode == "rgb_array":
            return (canvas * 255).astype(np.uint8)

        import matplotlib.pyplot as plt
        if self._fig is None:
            self._fig, self._ax = plt.subplots(figsize=(4, 4))
        self._ax.clear()
        self._ax.imshow(canvas)
        self._ax.set_xticks([])
        self._ax.set_yticks([])
        self._ax.set_title(f"Step {self._steps}")
        plt.pause(0.001)
        return None

    def close(self):
        if self._fig is not None:
            import matplotlib.pyplot as plt
            plt.close(self._fig)
            self._fig = None


def make_env(dynamic: bool = False, **kwargs) -> GridWorldMazeEnv:
    """Factory used by training scripts."""
    n_dyn = kwargs.pop("n_dynamic_obstacles", 3 if dynamic else 0)
    return GridWorldMazeEnv(n_dynamic_obstacles=n_dyn, **kwargs)
