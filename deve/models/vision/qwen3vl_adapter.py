"""Qwen3-VL adapter with a tiny fallback.

The real model path is configurable, but this tutorial project does not download
or require large weights. When transformers/model weights are unavailable, it
falls back to SimpleCNNEncoder + TinyTextEncoder.
"""

from __future__ import annotations

import torch
from torch import nn

from deve.models.language import TinyTextEncoder
from .multicamera_fusion import MultiCameraFusion
from .simple_cnn import SimpleCNNEncoder


class Qwen3VLAdapter(nn.Module):
    """Return a multimodal embedding [B, hidden_dim]."""

    def __init__(
        self,
        hidden_dim: int = 128,
        model_name_or_path: str | None = None,
        load_real_model: bool = False,
        freeze: bool = True,
        torch_dtype: str = "auto",
        device_map: str | None = None,
        camera_fusion: str = "mean",
        max_views: int = 4,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.model_name_or_path = model_name_or_path
        self.using_real_model = False
        self.image = SimpleCNNEncoder(hidden_dim, camera_fusion, max_views=max_views)
        self.text = TinyTextEncoder(hidden_dim)
        self.fuse = nn.Sequential(nn.LayerNorm(hidden_dim * 2), nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU())
        self.real_model = None
        self.processor = None
        self.real_proj = None
        self.real_status = "mock"
        self.camera_fusion = MultiCameraFusion(hidden_dim, camera_fusion, max_views=max_views)
        if load_real_model:
            try:
                import torch
                from transformers import AutoModelForImageTextToText, AutoProcessor

                dtype = torch.bfloat16 if torch_dtype == "bfloat16" else "auto"
                self.processor = AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True, local_files_only=True)
                self.real_model = AutoModelForImageTextToText.from_pretrained(
                    model_name_or_path,
                    trust_remote_code=True,
                    local_files_only=True,
                    torch_dtype=dtype,
                    device_map=device_map,
                )
                if freeze:
                    self.real_model.eval()
                    for p in self.real_model.parameters():
                        p.requires_grad_(False)
                real_dim = int(getattr(getattr(self.real_model.config, "text_config", None), "hidden_size", hidden_dim))
                self.real_proj = nn.Linear(real_dim, hidden_dim)
                self.using_real_model = True
                self.real_status = "real"
            except Exception as exc:
                self.using_real_model = False
                self.real_status = f"fallback: {type(exc).__name__}: {str(exc)[:160]}"

    def forward(self, image: torch.Tensor, texts: list[str]) -> torch.Tensor:
        if self.using_real_model:
            try:
                return self._forward_real(image, texts)
            except Exception as exc:
                self.using_real_model = False
                self.real_status = f"runtime fallback: {type(exc).__name__}: {str(exc)[:160]}"
        img = self.image(image)
        txt = self.text(texts, device=image.device)
        return self.fuse(torch.cat([img, txt], dim=-1))

    def _forward_real(self, image: torch.Tensor, texts: list[str]) -> torch.Tensor:
        """Run Qwen3-VL and pool the last hidden state.

        This path is intentionally conservative and inference-style. It is used
        as a representation adapter; policy heads remain small and trainable.
        """
        from PIL import Image

        assert self.processor is not None and self.real_model is not None and self.real_proj is not None
        device = next(self.real_model.parameters()).device
        image_cpu = image.detach().cpu()
        if image_cpu.ndim == 5:
            # Use the first view for the real VLM path; multi-view trainable
            # fusion remains available in the tiny encoder path.
            image_cpu = image_cpu[:, 0]
        pil_images = []
        for img in image_cpu:
            arr = (img.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype("uint8")
            pil_images.append(Image.fromarray(arr))
        inputs = self.processor(text=texts, images=pil_images, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            out = self.real_model(**inputs, output_hidden_states=True, use_cache=False)
        hidden = out.hidden_states[-1].float().mean(dim=1)
        return self.real_proj(hidden.to(self.real_proj.weight.device))
