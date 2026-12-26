"""
Module 2: Tabular Q-Learning Engine
=====================================
Implements the classic Q-table update rule with epsilon-greedy
exploration/exploitation and epsilon decay.

Q-update rule:
    Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]
"""

import numpy as np


class QLearningAgent:
    def __init__(
        self,
        n_rows: int,
        n_cols: int,
        n_actions: int = 4,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
    ):
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Q-table shape: (rows, cols, actions)
        self.q_table = np.zeros((n_rows, n_cols, n_actions), dtype=np.float32)

    def _to_cell(self, obs):
        """Convert normalized (row, col) observation back to grid indices."""
        r = int(round(obs[0] * (self.n_rows - 1)))
        c = int(round(obs[1] * (self.n_cols - 1)))
        return r, c

    def select_action(self, obs, greedy: bool = False) -> int:
        r, c = self._to_cell(obs)
        if not greedy and np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.q_table[r, c]))

    def update(self, obs, action, reward, next_obs, done):
        r, c = self._to_cell(obs)
        nr, nc = self._to_cell(next_obs)

        best_next_q = 0.0 if done else np.max(self.q_table[nr, nc])
        td_target = reward + self.gamma * best_next_q
        td_error = td_target - self.q_table[r, c, action]
        self.q_table[r, c, action] += self.alpha * td_error

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, path):
        np.save(path, self.q_table)

    def load(self, path):
        self.q_table = np.load(path)
