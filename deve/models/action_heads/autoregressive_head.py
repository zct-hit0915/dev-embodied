"""Autoregressive action head."""

from __future__ import annotations

import torch
from torch import nn


class AutoregressiveActionHead(nn.Module):
    """Predict actions one step at a time with a GRU."""

    def __init__(self, input_dim: int, action_dim: int, action_horizon: int, hidden_dim: int = 128):
        super().__init__()
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.init = nn.Linear(input_dim, hidden_dim)
        self.gru = nn.GRU(action_dim, hidden_dim, batch_first=True)
        self.out = nn.Linear(hidden_dim, action_dim)

    def forward(self, cond: torch.Tensor, teacher_actions: torch.Tensor | None = None) -> torch.Tensor:
        b = cond.shape[0]
        h0 = self.init(cond).unsqueeze(0)
        if teacher_actions is None:
            x = torch.zeros(b, self.action_horizon, self.action_dim, device=cond.device)
        else:
            zeros = torch.zeros(b, 1, self.action_dim, device=cond.device)
            x = torch.cat([zeros, teacher_actions[:, :-1]], dim=1)
        y, _ = self.gru(x, h0)
        return self.out(y)
