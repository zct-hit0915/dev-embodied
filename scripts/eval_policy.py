#!/usr/bin/env python
"""Closed-loop evaluation entrypoint."""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
import torch

from deve.eval import PointReachEnv, rollout_policy
from deve.models.act import ACTPolicy
from deve.train.checkpoint import load_checkpoint
from deve.train.distributed import resolve_device
from deve.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=False)
    parser.add_argument("--config", default="configs/model/act.yaml")
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    cfg = load_config(args.config)
    model = ACTPolicy(cfg)
    if args.checkpoint:
        load_checkpoint(args.checkpoint, model)
    device = resolve_device(args.device)
    env = PointReachEnv(state_dim=int(cfg.get("state_dim", 14)), action_dim=int(cfg.get("action_dim", 14)))
    metrics = rollout_policy(model, env, episodes=args.episodes, device=str(device), action_horizon=int(cfg.get("action_horizon", 20)))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
