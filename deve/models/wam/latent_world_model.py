"""Latent world model for action-conditioned future prediction."""

from __future__ import annotations

import torch
from torch import nn


class LatentWorldModel(nn.Module):
    """Predict next latent from current latent and an action chunk."""

    def __init__(self, latent_dim: int = 128, action_dim: int = 14, action_horizon: int = 20):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(latent_dim + action_dim * action_horizon),
            nn.Linear(latent_dim + action_dim * action_horizon, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )

    def forward(self, latent: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([latent, actions.flatten(1)], dim=-1))
