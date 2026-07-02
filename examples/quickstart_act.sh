#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/train_act.py --config configs/model/act.yaml --data-root data_subset --max-steps 20 --device auto
