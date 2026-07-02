#!/usr/bin/env python
"""Check optional real Qwen3-VL and WAN adapter loading."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from deve.models.vision import Qwen3VLAdapter
from deve.models.wam import WANAdapter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-path", default="/mnt/oss_models/vla_jepa/Qwen3-VL-2B-Instruct")
    parser.add_argument("--wan-path", default="/mnt/oss_models/wan/small")
    parser.add_argument("--load-qwen", action="store_true", help="Actually instantiate the Qwen3-VL 2B model.")
    parser.add_argument("--load-wan", action="store_true", help="Actually instantiate a local WAN/diffusers/checkpoint adapter.")
    args = parser.parse_args()

    report = {
        "qwen_path_exists": Path(args.qwen_path).exists(),
        "wan_path_exists": Path(args.wan_path).exists(),
        "qwen_load_requested": args.load_qwen,
        "wan_load_requested": args.load_wan,
    }
    qwen = Qwen3VLAdapter(hidden_dim=16, model_name_or_path=args.qwen_path, load_real_model=args.load_qwen)
    report["qwen_using_real_model"] = qwen.using_real_model
    report["qwen_status"] = qwen.real_status
    wan = WANAdapter(hidden_dim=16, model_name_or_path=args.wan_path, load_real_model=args.load_wan)
    report["wan_using_real_model"] = wan.real_model is not None
    report["wan_status"] = wan.real_status
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
