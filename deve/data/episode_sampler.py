"""Episode sampling helpers."""

from __future__ import annotations

import random


class EpisodeSampler:
    """Samples a frame index from each episode while respecting action horizon."""

    def __init__(self, lengths: list[int], action_horizon: int):
        self.lengths = lengths
        self.action_horizon = action_horizon

    def sample(self, episode_i: int) -> int:
        length = self.lengths[episode_i]
        high = max(0, length - self.action_horizon)
        return random.randint(0, high) if high > 0 else 0
