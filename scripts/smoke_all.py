#!/usr/bin/env python
"""One-command smoke check for the deliverable tutorial project."""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from deve.data import LeRobotAnyverseDataset
from deve.data.collators import robot_collate
from deve.models.act import ACTPolicy
from deve.models.diffusion_policy import DiffusionPolicy
from deve.models.vla import VLAPolicy
from deve.models.wam import WAMPolicy
from deve.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--max-episodes", type=int, default=2)
    parser.add_argument("--decode-video", action="store_true")
    parser.add_argument("--image-key", default=None)
    args = parser.parse_args()

    cfg = load_config("configs/model/act.yaml")
    ds = LeRobotAnyverseDataset(
        args.data_root,
        max_episodes=args.max_episodes,
        action_horizon=int(cfg.get("action_horizon", 20)),
        image_size=int(cfg.get("image_size", 64)),
        decode_video=args.decode_video,
        image_keys=args.image_key,
    )
    batch = robot_collate([ds[0], ds[min(1, len(ds) - 1)]])
    base = {
        "action_dim": ds.action_dim,
        "state_dim": ds.state_dim,
        "action_horizon": batch["actions"].shape[1],
        "image_size": batch["image"].shape[-1],
        "hidden_dim": 32,
        "num_layers": 1,
        "num_heads": 4,
        "train": {"batch_size": 2},
    }
    models = [ACTPolicy(base), DiffusionPolicy(base), VLAPolicy({**base, "action_head": "act"}), WAMPolicy(base)]
    losses = []
    for model in models:
        out = model(batch)
        losses.append(float(out["loss"].detach()))
    print({"dataset_len": len(ds), "image_shape": tuple(batch["image"].shape), "losses": losses})


if __name__ == "__main__":
    main()
