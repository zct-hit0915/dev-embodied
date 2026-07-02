"""Teaching Diffusion Policy."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from deve.models.action_heads import DiffusionActionHead
from deve.models.language import TinyTextEncoder
from deve.models.vision import SimpleCNNEncoder
from .scheduler import DDPMScheduler


class DiffusionPolicy(nn.Module):
    """DDPM-style behavior cloning over action chunks."""

    def __init__(self, cfg: dict):
        super().__init__()
        hidden = int(cfg.get("hidden_dim", 128))
        self.action_dim = int(cfg.get("action_dim", 14))
        self.action_horizon = int(cfg.get("action_horizon", 20))
        self.vision = SimpleCNNEncoder(hidden, cfg.get("camera_fusion", "mean"), int(cfg.get("max_views", 4)))
        self.text = TinyTextEncoder(hidden)
        self.state = nn.Linear(int(cfg.get("state_dim", 14)), hidden)
        self.fuse = nn.Sequential(nn.LayerNorm(hidden * 3), nn.Linear(hidden * 3, hidden), nn.GELU())
        self.scheduler = DDPMScheduler(int(cfg.get("num_diffusion_steps", 32)))
        self.denoiser = DiffusionActionHead(hidden, self.action_dim, self.action_horizon, hidden)

    def encode(self, batch: dict) -> torch.Tensor:
        return self.fuse(
            torch.cat(
                [
                    self.vision(batch["image"]),
                    self.state(batch["state"]),
                    self.text(batch["text"], device=batch["image"].device),
                ],
                dim=-1,
            )
        )

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        cond = self.encode(batch)
        self.scheduler.to(cond.device)
        actions = batch["actions"]
        b = actions.shape[0]
        t = torch.randint(0, self.scheduler.num_train_timesteps, (b,), device=actions.device)
        noise = torch.randn_like(actions)
        noisy = self.scheduler.add_noise(actions, noise, t)
        pred_noise = self.denoiser(noisy, t, cond)
        return {"noise": pred_noise, "loss": F.mse_loss(pred_noise, noise)}

    @torch.no_grad()
    def sample(self, batch: dict, steps: int = 8) -> torch.Tensor:
        cond = self.encode(batch)
        x = torch.randn(cond.shape[0], self.action_horizon, self.action_dim, device=cond.device)
        self.scheduler.to(cond.device)
        for t_int in reversed(range(min(steps, self.scheduler.num_train_timesteps))):
            t = torch.full((cond.shape[0],), t_int, device=cond.device, dtype=torch.long)
            noise = self.denoiser(x, t, cond)
            x = x - noise / max(steps, 1)
        return x
