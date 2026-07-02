#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/train_dp.py --config configs/model/diffusion_policy.yaml --data-root data_subset --max-steps 20 --device auto
