"""Vision-Language-Action tutorial policy."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from deve.models.action_heads import (
    ACTActionHead,
    AutoregressiveActionHead,
    DiffusionActionHead,
    MLPActionHead,
)
from deve.models.diffusion_policy import DDPMScheduler
from deve.models.vision import Qwen3VLAdapter


class VLAPolicy(nn.Module):
    """StarVLA-like wrapper with pluggable action heads."""

    def __init__(self, cfg: dict):
        super().__init__()
        hidden = int(cfg.get("hidden_dim", 128))
        self.action_dim = int(cfg.get("action_dim", 14))
        self.action_horizon = int(cfg.get("action_horizon", 20))
        vlm_cfg = dict(cfg.get("vlm", {}))
        vlm_cfg.setdefault("camera_fusion", cfg.get("camera_fusion", "mean"))
        vlm_cfg.setdefault("max_views", int(cfg.get("max_views", 4)))
        self.vlm = Qwen3VLAdapter(hidden, **vlm_cfg)
        self.state = nn.Linear(int(cfg.get("state_dim", 14)), hidden)
        self.fuse = nn.Sequential(nn.LayerNorm(hidden * 2), nn.Linear(hidden * 2, hidden), nn.GELU())
        head = cfg.get("action_head", "act")
        self.head_type = head
        if head == "mlp":
            self.head = MLPActionHead(hidden, self.action_dim, self.action_horizon, hidden)
        elif head == "diffusion":
            self.head = DiffusionActionHead(hidden, self.action_dim, self.action_horizon, hidden)
            self.scheduler = DDPMScheduler(int(cfg.get("num_diffusion_steps", 32)))
        elif head == "autoregressive":
            self.head = AutoregressiveActionHead(hidden, self.action_dim, self.action_horizon, hidden)
        else:
            self.head = ACTActionHead(hidden, self.action_dim, self.action_horizon, hidden, num_layers=int(cfg.get("num_layers", 1)))

    def encode(self, batch: dict) -> torch.Tensor:
        mm = self.vlm(batch["image"], batch["text"])
        return self.fuse(torch.cat([mm, self.state(batch["state"])], dim=-1))

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        cond = self.encode(batch)
        target = batch["actions"]
        if self.head_type == "diffusion":
            self.scheduler.to(cond.device)
            t = torch.randint(0, self.scheduler.num_train_timesteps, (target.shape[0],), device=target.device)
            noise = torch.randn_like(target)
            noisy = self.scheduler.add_noise(target, noise, t)
            pred_noise = self.head(noisy, t, cond)
            return {"noise": pred_noise, "loss": F.mse_loss(pred_noise, noise)}
        if self.head_type == "autoregressive":
            pred = self.head(cond, teacher_actions=target)
        else:
            pred = self.head(cond)
        return {"actions": pred, "loss": F.mse_loss(pred, target)}
