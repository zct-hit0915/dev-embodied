"""Multi-camera feature fusion modules."""

from __future__ import annotations

import torch
from torch import nn


class MultiCameraFusion(nn.Module):
    """Fuse per-camera embeddings [B, V, D] into [B, D].

    Modes:
      mean: average views
      concat: concatenate up to max_views then project
      attention: learned query attention over views
    """

    def __init__(self, hidden_dim: int, mode: str = "mean", max_views: int = 4):
        super().__init__()
        self.mode = mode
        self.hidden_dim = hidden_dim
        self.max_views = max_views
        if mode == "concat":
            self.proj = nn.Sequential(nn.LayerNorm(hidden_dim * max_views), nn.Linear(hidden_dim * max_views, hidden_dim), nn.GELU())
        elif mode == "attention":
            self.query = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
            self.attn = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
            self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            return x
        if self.mode == "attention":
            q = self.query.expand(x.shape[0], -1, -1)
            out, _ = self.attn(q, x, x)
            return self.norm(out.squeeze(1))
        if self.mode == "concat":
            b, v, d = x.shape
            if v < self.max_views:
                pad = torch.zeros(b, self.max_views - v, d, device=x.device, dtype=x.dtype)
                x = torch.cat([x, pad], dim=1)
            x = x[:, : self.max_views]
            return self.proj(x.flatten(1))
        return x.mean(dim=1)
