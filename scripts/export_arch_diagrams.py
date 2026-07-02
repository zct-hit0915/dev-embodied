#!/usr/bin/env python
"""Export Mermaid architecture diagrams used by the docs."""

from __future__ import annotations

from pathlib import Path

DIAGRAMS = {
    "act.mmd": """flowchart LR
  I[image: BxVx3xHxW] --> CNN[SimpleCNN + camera fusion]
  S[state: BxDs] --> SP[State projection]
  T[text prompt] --> TE[TinyText/Qwen3-VL]
  CNN --> F[Fusion MLP]
  SP --> F
  TE --> F
  F --> D[Transformer decoder queries]
  D --> A[action chunk: BxHxDa]
""",
    "diffusion_policy.mmd": """flowchart LR
  A0[clean action chunk a0] --> Noise[add DDPM noise]
  T[timestep t] --> Noise
  Obs[image/state/text condition] --> C[condition encoder]
  Noise --> Den[Denoiser Transformer]
  C --> Den
  T --> Den
  Den --> E[predicted noise eps_hat]
""",
    "vla_wam.mmd": """flowchart LR
  Img[multi-camera images] --> VLM[Qwen3-VL adapter or tiny fallback]
  Lang[language] --> VLM
  State[state] --> Fuse[VLA fusion]
  VLM --> Fuse
  Fuse --> Head[MLP/ACT/DP/AR action head]
  Head --> Actions[action chunk]
  Fuse --> WM[latent world model]
  Actions --> WM
  WM --> Future[predicted future latent]
""",
}


def main() -> None:
    out = Path("docs/assets")
    out.mkdir(parents=True, exist_ok=True)
    for name, text in DIAGRAMS.items():
        (out / name).write_text(text, encoding="utf-8")
        print(out / name)


if __name__ == "__main__":
    main()
