"""Diffusion action denoiser head."""

from __future__ import annotations

import torch
from torch import nn


class SinusoidalTimestep(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(torch.linspace(0, -8, half, device=timesteps.device))
        args = timesteps.float()[:, None] * freqs[None]
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = torch.nn.functional.pad(emb, (0, 1))
        return emb


class DiffusionActionHead(nn.Module):
    """Predict noise for a noisy action chunk.

    noisy_actions: [B, H, A], timesteps: [B], cond: [B, D]
    returns predicted noise [B, H, A]
    """

    def __init__(self, input_dim: int, action_dim: int, action_horizon: int, hidden_dim: int = 128):
        super().__init__()
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.timestep = SinusoidalTimestep(hidden_dim)
        self.action_proj = nn.Linear(action_dim, hidden_dim)
        self.cond_proj = nn.Linear(input_dim, hidden_dim)
        layer = nn.TransformerEncoderLayer(hidden_dim, nhead=4, dim_feedforward=hidden_dim * 4, batch_first=True)
        self.net = nn.TransformerEncoder(layer, num_layers=2)
        self.out = nn.Linear(hidden_dim, action_dim)

    def forward(self, noisy_actions: torch.Tensor, timesteps: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t = self.timestep(timesteps).unsqueeze(1)
        c = self.cond_proj(cond).unsqueeze(1)
        x = self.action_proj(noisy_actions) + t + c
        return self.out(self.net(x))
