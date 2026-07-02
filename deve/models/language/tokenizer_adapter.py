"""Tiny text encoder that needs no external tokenizer download."""

from __future__ import annotations

import hashlib

import torch
from torch import nn


class TinyTextEncoder(nn.Module):
    """Hash-token text encoder for prompts.

    It is deliberately simple so VLA scripts run without transformers or model
    weights. Texts become token ids by stable hashing, then mean pooling.
    """

    def __init__(self, hidden_dim: int = 128, vocab_size: int = 4096, max_tokens: int = 32):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.max_tokens = max_tokens
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.proj = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.Tanh())

    def _ids(self, text: str, device: torch.device) -> torch.Tensor:
        words = text.lower().split()[: self.max_tokens] or ["task"]
        ids = []
        for w in words:
            h = hashlib.sha1(w.encode("utf-8")).hexdigest()
            ids.append(int(h[:8], 16) % self.vocab_size)
        while len(ids) < self.max_tokens:
            ids.append(0)
        return torch.tensor(ids, dtype=torch.long, device=device)

    def forward(self, texts: list[str], device: torch.device | None = None) -> torch.Tensor:
        device = device or self.embedding.weight.device
        ids = torch.stack([self._ids(t, device) for t in texts], dim=0)
        emb = self.embedding(ids).mean(dim=1)
        return self.proj(emb)
