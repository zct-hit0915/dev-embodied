"""Teaching ACT policy."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from deve.models.action_heads import ACTActionHead
from deve.models.language import TinyTextEncoder
from deve.models.vision import SimpleCNNEncoder


class ACTPolicy(nn.Module):
    """Action Chunking Transformer baseline.

    The policy predicts H future actions at once instead of one action per frame.
    This makes behavior cloning less myopic and matches common robot-control
    inference where only the first few actions are executed before replanning.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        hidden = int(cfg.get("hidden_dim", 128))
        self.action_dim = int(cfg.get("action_dim", 14))
        self.action_horizon = int(cfg.get("action_horizon", 20))
        self.loss_type = cfg.get("loss_type", "mse")
        self.vision = SimpleCNNEncoder(hidden, cfg.get("camera_fusion", "mean"), int(cfg.get("max_views", 4)))
        self.text = TinyTextEncoder(hidden)
        self.state = nn.Linear(int(cfg.get("state_dim", 14)), hidden)
        self.fuse = nn.Sequential(nn.LayerNorm(hidden * 3), nn.Linear(hidden * 3, hidden), nn.GELU())
        self.head = ACTActionHead(
            hidden,
            self.action_dim,
            self.action_horizon,
            hidden_dim=hidden,
            num_layers=int(cfg.get("num_layers", 2)),
            num_heads=int(cfg.get("num_heads", 4)),
            dropout=float(cfg.get("dropout", 0.1)),
        )

    def encode(self, batch: dict) -> torch.Tensor:
        img = self.vision(batch["image"])
        state = self.state(batch["state"])
        text = self.text(batch["text"], device=batch["image"].device)
        return self.fuse(torch.cat([img, state, text], dim=-1))

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        pred = self.head(self.encode(batch))
        out = {"actions": pred}
        if "actions" in batch:
            target = batch["actions"]
            loss = F.l1_loss(pred, target) if self.loss_type == "l1" else F.mse_loss(pred, target)
            out["loss"] = loss
        return out
