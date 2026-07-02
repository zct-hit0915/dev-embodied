#!/usr/bin/env python
"""Report Python, torch, and PPU/GPU visibility."""

from __future__ import annotations

import json
import platform
import sys

import torch

import _bootstrap  # noqa: F401
from deve.train.distributed import env_report


def main() -> None:
    report = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__, **env_report()}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
