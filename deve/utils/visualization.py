"""Visualization utilities with graceful fallbacks."""

from __future__ import annotations

from pathlib import Path

import torch


def save_tensor_image(image: torch.Tensor, path: str | Path) -> None:
    """Save a CHW tensor in [0, 1] if Pillow is available."""
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = image.detach().cpu().clamp(0, 1)
    if img.ndim == 4:
        img = img[0]
    arr = (img.permute(1, 2, 0).numpy() * 255).astype("uint8")
    Image.fromarray(arr).save(path)
