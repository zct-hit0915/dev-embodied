#!/usr/bin/env python
"""Inspect LeRobot-style Anyverse data without modifying it."""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from deve.data.lerobot_dataset import inspect_lerobot_root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--max-roots", type=int, default=8)
    parser.add_argument("--max-episodes", type=int, default=8)
    args = parser.parse_args()
    report = inspect_lerobot_root(args.data_root, args.max_roots, args.max_episodes)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
