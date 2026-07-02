#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/train_vla.py --config configs/model/vla_qwen3vl.yaml --data-root data_subset --max-steps 20 --device auto
