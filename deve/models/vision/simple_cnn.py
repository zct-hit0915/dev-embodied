"""A tiny CNN image encoder for smoke tests."""

from __future__ import annotations

import torch
from torch import nn

from .multicamera_fusion import MultiCameraFusion


class SimpleCNNEncoder(nn.Module):
    """Encode images [B, 3, H, W] into [B, hidden_dim]."""

    def __init__(self, hidden_dim: int = 128, camera_fusion: str = "mean", max_views: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, hidden_dim, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.camera_fusion = MultiCameraFusion(hidden_dim, camera_fusion, max_views=max_views)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim == 5:
            # [B, V, 3, H, W] -> encode each camera, then average views.
            b, v = image.shape[:2]
            emb = self.net(image.flatten(0, 1)).flatten(1)
            return self.camera_fusion(emb.view(b, v, -1))
        return self.net(image).flatten(1)
