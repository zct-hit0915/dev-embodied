"""VLA-JEPA-style future latent prediction module."""

from __future__ import annotations

import torch
from torch import nn

from .losses import latent_mse


class VLAJEPAStyleEncoder(nn.Module):
    """Context encoder, target encoder, and predictor for future latents."""

    def __init__(self, state_dim: int = 14, action_dim: int = 14, hidden_dim: int = 128, action_horizon: int = 20):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.target = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.predictor = nn.Sequential(
            nn.LayerNorm(hidden_dim + action_dim * action_horizon),
            nn.Linear(hidden_dim + action_dim * action_horizon, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, state: torch.Tensor, actions: torch.Tensor, next_state: torch.Tensor) -> dict[str, torch.Tensor]:
        ctx = self.context(state)
        tgt = self.target(next_state)
        pred = self.predictor(torch.cat([ctx, actions.flatten(1)], dim=-1))
        return {"pred": pred, "target": tgt, "loss": latent_mse(pred, tgt)}
