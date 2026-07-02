"""WAN video model adapter placeholder."""

from __future__ import annotations

import torch
from torch import nn
from pathlib import Path


class WANAdapter(nn.Module):
    """Interface placeholder for small WAN-style video/world models."""

    def __init__(self, hidden_dim: int = 128, model_name_or_path: str | None = None, load_real_model: bool = False, freeze: bool = True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.model_name_or_path = model_name_or_path
        self.load_real_model = load_real_model
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.real_model = None
        self.real_status = "mock"
        if load_real_model and model_name_or_path:
            self._try_load_real(model_name_or_path, freeze=freeze)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if self.real_model is not None:
            try:
                return self._forward_real(latent)
            except Exception as exc:
                self.real_status = f"runtime fallback: {type(exc).__name__}: {str(exc)[:160]}"
                self.real_model = None
        return self.proj(latent)

    def _try_load_real(self, model_name_or_path: str, freeze: bool = True) -> None:
        path = Path(model_name_or_path)
        try:
            if not path.exists():
                raise FileNotFoundError(str(path))
            # Generic local checkpoint path for small latent world/video models.
            ckpts = list(path.glob("*.pt")) + list(path.glob("*.pth"))
            if ckpts:
                state = torch.load(ckpts[0], map_location="cpu")
                model = nn.Sequential(nn.LayerNorm(self.hidden_dim), nn.Linear(self.hidden_dim, self.hidden_dim), nn.GELU(), nn.Linear(self.hidden_dim, self.hidden_dim))
                sd = state.get("model", state) if isinstance(state, dict) else state
                model.load_state_dict(sd, strict=False)
                self.real_model = model
                self.real_status = f"checkpoint:{ckpts[0].name}"
                return
            # Diffusers pipelines are heavy and heterogeneous; load only enough
            # to verify a local WAN-style directory is usable, then keep the
            # latent adapter API stable.
            from diffusers import DiffusionPipeline

            self.real_model = DiffusionPipeline.from_pretrained(path, local_files_only=True)
            self.real_status = "diffusers_pipeline"
            if freeze and hasattr(self.real_model, "eval"):
                self.real_model.eval()
        except Exception as exc:
            self.real_model = None
            self.real_status = f"fallback: {type(exc).__name__}: {str(exc)[:160]}"

    def _forward_real(self, latent: torch.Tensor) -> torch.Tensor:
        if isinstance(self.real_model, nn.Module):
            return self.real_model(latent)
        # A video generation pipeline does not naturally consume compact robot
        # latents in this tutorial API, so the trainable projection remains the
        # policy-side adapter while real pipeline integration is explicit.
        return self.proj(latent)
