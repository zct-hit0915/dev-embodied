"""Shared script helpers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401
from deve.data import LeRobotAnyverseDataset
from deve.train import SimpleTrainer
from deve.utils.config import load_config


def add_train_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-episodes", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--decode-video", action="store_true", help="Read real video frames instead of zero-image placeholders.")
    parser.add_argument("--image-key", default=None, help="Camera key or comma-separated keys. Use all for every discovered camera.")
    return parser


def build_dataset_and_cfg(args) -> tuple[LeRobotAnyverseDataset, dict]:
    cfg = load_config(args.config)
    ds = LeRobotAnyverseDataset(
        args.data_root,
        max_episodes=args.max_episodes,
        observation_horizon=int(cfg.get("obs_horizon", 1)),
        action_horizon=int(cfg.get("action_horizon", 20)),
        image_size=int(cfg.get("image_size", 64)),
        image_key=args.image_key or cfg.get("image_key"),
        image_keys=args.image_key or cfg.get("image_keys"),
        decode_video=bool(args.decode_video or cfg.get("decode_video", False)),
        stats_cache=Path(args.data_root) / "dataset_statistics.json",
    )
    cfg["action_dim"] = ds.action_dim
    cfg["state_dim"] = ds.state_dim
    if args.batch_size:
        cfg.setdefault("train", {})["batch_size"] = args.batch_size
    return ds, cfg


def run_training(args, model_cls) -> None:
    ds, cfg = build_dataset_and_cfg(args)
    model = model_cls(cfg)
    print(json.dumps({"dataset_len": len(ds), "action_dim": ds.action_dim, "state_dim": ds.state_dim}, indent=2))
    trainer = SimpleTrainer(model, cfg, device=args.device)
    trainer.fit(ds, max_steps=args.max_steps, batch_size=args.batch_size, num_workers=args.num_workers)
