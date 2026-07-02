"""Minimal DDPM scheduler for action chunks."""

from __future__ import annotations

import torch


class DDPMScheduler:
    def __init__(self, num_train_timesteps: int = 32, beta_start: float = 1e-4, beta_end: float = 2e-2):
        self.num_train_timesteps = num_train_timesteps
        betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)

    def to(self, device: torch.device):
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        return self

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        a = self.alphas_cumprod[timesteps].view(-1, 1, 1)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise
