#!/usr/bin/env python
from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from deve.models.diffusion_policy import DiffusionPolicy
from scripts._common import add_train_args, run_training


def main() -> None:
    parser = add_train_args(argparse.ArgumentParser(description="Train tutorial Diffusion Policy."))
    run_training(parser.parse_args(), DiffusionPolicy)


if __name__ == "__main__":
    main()
