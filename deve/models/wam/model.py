"""World Action Model tutorial policy."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from deve.models.action_heads import ACTActionHead
from deve.models.language import TinyTextEncoder
from deve.models.vision import SimpleCNNEncoder
from .latent_world_model import LatentWorldModel
from .wan_adapter import WANAdapter


class WAMPolicy(nn.Module):
    """Policy with an auxiliary latent future prediction loss."""

    def __init__(self, cfg: dict):
        super().__init__()
        hidden = int(cfg.get("hidden_dim", 128))
        self.action_dim = int(cfg.get("action_dim", 14))
        self.action_horizon = int(cfg.get("action_horizon", 20))
        self.world_loss_weight = float(cfg.get("world_loss_weight", 0.2))
        self.vision = SimpleCNNEncoder(hidden, cfg.get("camera_fusion", "mean"), int(cfg.get("max_views", 4)))
        self.text = TinyTextEncoder(hidden)
        self.state = nn.Linear(int(cfg.get("state_dim", 14)), hidden)
        self.next_state = nn.Linear(int(cfg.get("state_dim", 14)), hidden)
        self.fuse = nn.Sequential(nn.LayerNorm(hidden * 3), nn.Linear(hidden * 3, hidden), nn.GELU())
        self.action_head = ACTActionHead(hidden, self.action_dim, self.action_horizon, hidden, num_layers=int(cfg.get("num_layers", 1)))
        self.world = LatentWorldModel(hidden, self.action_dim, self.action_horizon)
        self.wan = WANAdapter(hidden, **cfg.get("wan", {}))

    def encode(self, batch: dict) -> torch.Tensor:
        return self.fuse(
            torch.cat(
                [self.vision(batch["image"]), self.state(batch["state"]), self.text(batch["text"], batch["image"].device)],
                dim=-1,
            )
        )

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        latent = self.encode(batch)
        pred_actions = self.action_head(latent)
        pred_next = self.world(latent, batch["actions"])
        target_next = self.next_state(batch["next_state"]).detach()
        world_loss = F.mse_loss(self.wan(pred_next), target_next)
        action_loss = F.mse_loss(pred_actions, batch["actions"])
        return {
            "actions": pred_actions,
            "world_latent": pred_next,
            "action_loss": action_loss,
            "world_loss": world_loss,
            "loss": action_loss + self.world_loss_weight * world_loss,
        }
