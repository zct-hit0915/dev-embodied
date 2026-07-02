"""Batch collation for tutorial policies."""

from __future__ import annotations

import torch


def robot_collate(batch: list[dict]) -> dict:
    out = {}
    tensor_keys = ["image", "state", "actions", "next_state"]
    for k in tensor_keys:
        out[k] = torch.stack([b[k] for b in batch], dim=0)
    out["text"] = [b["text"] for b in batch]
    out["episode_path"] = [b.get("episode_path", "") for b in batch]
    out["frame_index"] = torch.tensor([b.get("frame_index", 0) for b in batch], dtype=torch.long)
    return out
