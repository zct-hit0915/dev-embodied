"""A lightweight closed-loop environment for policy smoke evaluation."""

from __future__ import annotations

import numpy as np


class PointReachEnv:
    """State-only reaching task with image placeholder.

    State is [position(2), goal(2), padding...]. The action's first two dims move
    the point. This is not a robotics benchmark; it is a deterministic closed-loop
    harness for testing rollout code without a simulator install.
    """

    def __init__(self, state_dim: int = 14, action_dim: int = 14, max_steps: int = 50, seed: int = 0):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.pos = np.zeros(2, dtype=np.float32)
        self.goal = np.zeros(2, dtype=np.float32)

    def reset(self):
        self.t = 0
        self.pos = self.rng.uniform(-1, 1, size=2).astype(np.float32)
        self.goal = self.rng.uniform(-1, 1, size=2).astype(np.float32)
        return self._obs()

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        self.pos = self.pos + np.clip(action[:2], -0.1, 0.1)
        self.t += 1
        dist = float(np.linalg.norm(self.goal - self.pos))
        reward = -dist
        done = dist < 0.05 or self.t >= self.max_steps
        return self._obs(), reward, done, {"distance": dist, "success": dist < 0.05}

    def _obs(self):
        state = np.zeros(self.state_dim, dtype=np.float32)
        state[:2] = self.pos
        state[2:4] = self.goal
        image = np.zeros((3, 64, 64), dtype=np.float32)
        return {"state": state, "image": image, "text": "Move the point to the target."}
