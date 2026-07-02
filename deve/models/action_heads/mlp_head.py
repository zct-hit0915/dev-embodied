"""MLP action head."""

from __future__ import annotations

import torch
from torch import nn


class MLPActionHead(nn.Module):
    """Predict an action chunk [B, H, A] from condition [B, D]."""

    def __init__(self, input_dim: int, action_dim: int, action_horizon: int, hidden_dim: int = 128):
        super().__init__()
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, action_horizon * action_dim),
        )

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        x = self.net(cond)
        return x.view(cond.shape[0], self.action_horizon, self.action_dim)
