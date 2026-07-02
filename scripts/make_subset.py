#!/usr/bin/env python
"""Create a tiny copy of LeRobot parquet/video files for smoke tests."""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from deve.data.lerobot_dataset import make_lerobot_subset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--max-episodes", type=int, default=16)
    args = parser.parse_args()
    copied = make_lerobot_subset(args.data_root, args.out_root, args.max_episodes)
    print(json.dumps({"out_root": args.out_root, "copied_parquet": len(copied), "examples": [str(p) for p in copied[:5]]}, indent=2))


if __name__ == "__main__":
    main()
