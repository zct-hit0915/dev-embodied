#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/train_wam.py --config configs/model/wam_wan.yaml --data-root data_subset --max-steps 20 --device auto
