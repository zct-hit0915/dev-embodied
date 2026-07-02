"""ACT-style chunked action Transformer head."""

from __future__ import annotations

import torch
from torch import nn


class ACTActionHead(nn.Module):
    """A small decoder that predicts a full future action chunk.

    cond: [B, D]
    output: [B, action_horizon, action_dim]
    """

    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        action_horizon: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.cond_proj = nn.Linear(input_dim, hidden_dim)
        self.query = nn.Parameter(torch.randn(1, action_horizon, hidden_dim) * 0.02)
        layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.out = nn.Linear(hidden_dim, action_dim)

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        memory = self.cond_proj(cond).unsqueeze(1)  # [B, 1, D]
        query = self.query.expand(cond.shape[0], -1, -1)
        x = self.decoder(query, memory)
        return self.out(x)
