#!/usr/bin/env python
"""Print a compact episode sample summary."""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from deve.data import LeRobotAnyverseDataset
from deve.utils.visualization import save_tensor_image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--decode-video", action="store_true")
    parser.add_argument("--image-key", default="head", help="Camera key, comma-separated keys, or all.")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    ds = LeRobotAnyverseDataset(args.data_root, max_episodes=4, decode_video=args.decode_video, image_keys=args.image_key)
    sample = ds[args.index]
    print({k: (tuple(v.shape) if hasattr(v, "shape") else v) for k, v in sample.items()})
    if args.out:
        image = sample["image"][0] if sample["image"].ndim == 4 else sample["image"]
        save_tensor_image(image, args.out)
        print({"saved_image": args.out})


if __name__ == "__main__":
    main()
