"""A small ViT-like encoder used for JEPA-style examples."""

from __future__ import annotations

import torch
from torch import nn


class TinyViTEncoder(nn.Module):
    """Patchify images and run a compact Transformer encoder."""

    def __init__(self, image_size: int = 64, patch_size: int = 16, hidden_dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.patch = nn.Conv2d(3, hidden_dim, kernel_size=patch_size, stride=patch_size)
        num_patches = (image_size // patch_size) ** 2
        self.pos = nn.Parameter(torch.zeros(1, num_patches, hidden_dim))
        layer = nn.TransformerEncoderLayer(hidden_dim, nhead=4, dim_feedforward=hidden_dim * 4, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim == 5:
            b, v = image.shape[:2]
            out = self.forward(image.flatten(0, 1))
            return out.view(b, v, -1).mean(dim=1)
        x = self.patch(image).flatten(2).transpose(1, 2)  # [B, P, D]
        x = self.encoder(x + self.pos[:, : x.shape[1]])
        return x.mean(dim=1)
