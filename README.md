# dev-embodied

`dev-embodied` is a tutorial-first embodied AI project for revising and reproducing core training patterns behind ACT, Diffusion Policy, VLA, WAM, and V-JEPA/VLA-JEPA-style representation learning.

It is not an official implementation of StarVLA, VLA-JEPA, V-JEPA 2, ACT, Diffusion Policy, or WAN. The goal is a small, readable, runnable codebase in the spirit of MiniMind: each module should be easy to inspect, smoke-test, and extend.

## Architecture

```mermaid
flowchart LR
  D[LeRobot / Anyverse data] --> L[LeRobotAnyverseDataset]
  L --> B[batch: image, state, text, actions]
  B --> ACT[ACT Policy]
  B --> DP[Diffusion Policy]
  B --> VLA[VLA / Qwen3VLAdapter]
  B --> WAM[WAM + latent world model]
  B --> JEPA[V-JEPA/VLA-JEPA style pretrain]
  VLA --> H1[MLP head]
  VLA --> H2[ACT head]
  VLA --> H3[Diffusion head]
  VLA --> H4[Autoregressive head]
```

## Modules

- **ACT**: chunked action prediction with a tiny Transformer decoder.
- **Diffusion Policy**: DDPM-style noise prediction over action chunks.
- **VLA**: vision-language-action wrapper with `Qwen3VLAdapter`; falls back to tiny encoders if no real VLM is loaded.
- **WAM**: action-conditioned latent future prediction as an auxiliary policy loss.
- **JEPA style**: context encoder, target encoder, predictor, and latent prediction loss.
- **Multi-camera fusion**: `mean`, `concat`, and learned `attention` modes.

## Data

Default data path:

```bash
/mnt/oss_data/anyverse_robochallenge/
```

The loader detects LeRobot-style repos containing `meta/info.json`, `data/**/*.parquet`, and optional `videos/**/*.mp4`. The first release prioritizes state/action training and uses zero-image placeholders when video decoding is not wired in.

Real video frame decoding is available but disabled by default for fast CPU smoke tests:

```bash
python scripts/visualize_episode.py \
  --data-root /mnt/oss_data/anyverse_robochallenge/ \
  --decode-video \
  --image-key head \
  --out outputs/debug_frame.jpg
```

Inspect data:

```bash
python scripts/inspect_lerobot_data.py \
  --data-root /mnt/oss_data/anyverse_robochallenge/
```

Create a small subset:

```bash
python scripts/make_subset.py \
  --data-root /mnt/oss_data/anyverse_robochallenge/ \
  --out-root /mnt/workspace/zct/deve/data_subset \
  --max-episodes 16
```

## Quick Start

```bash
cd /mnt/workspace/zct/deve
python -m pytest tests -q

python scripts/smoke_all.py --data-root /mnt/workspace/zct/deve/data_subset

python scripts/train_act.py \
  --config configs/model/act.yaml \
  --data-root /mnt/workspace/zct/deve/data_subset \
  --max-steps 20 \
  --device auto
```

Model diagrams, formulas, and key code snippets are in `docs/10_model_visualization_and_math.md`.

Optional real adapter checks:

```bash
python scripts/check_real_adapters.py
```

Other smoke runs:

```bash
python scripts/train_dp.py --config configs/model/diffusion_policy.yaml --data-root data_subset --max-steps 20 --device auto
python scripts/train_vla.py --config configs/model/vla_qwen3vl.yaml --data-root data_subset --max-steps 20 --device auto
python scripts/train_wam.py --config configs/model/wam_wan.yaml --data-root data_subset --max-steps 20 --device auto
```

## Environment

No conda is required. A simple venv works:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Check PPU/GPU visibility:

```bash
python scripts/sanity_check_env.py
```

Single-card debug:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_act.py --config configs/model/act.yaml --data-root data_subset --max-steps 20 --device auto
```

4-card/4-PPU template:

```bash
torchrun --nproc_per_node=4 scripts/train_act.py \
  --config configs/model/act.yaml \
  --data-root data_subset \
  --max-steps 1000 \
  --device auto
```

The trainer detects `torchrun` environment variables and wraps the model with PyTorch DDP. Use `--decode-video` only after confirming storage throughput is acceptable.

## Relation To Prior Work

- **StarVLA** inspires the VLA wrapper, multimodal fusion, and pluggable action head direction.
- **VLA-JEPA / V-JEPA 2** inspire latent representation and future prediction pretraining modules.
- **ACT** and **Diffusion Policy** are implemented as compact behavior cloning baselines.
- **MiniMind** inspires the small, readable, tutorial-oriented engineering style.

## Roadmap

- Decode real LeRobot video frames and support multi-camera image tensors.
- Load real Qwen3-VL weights through `Qwen3VLAdapter`.
- Add real WAN video/world-model adapter.
- Add DDP training wrapper for 4 PPU runs.
- Add simulator rollout and LeRobot bimanual task evaluation.
- Compare ACT, DP, VLA, and WAM on the same subset protocol.

## Disclaimer

This is an educational reproduction project. It is not an official implementation and does not claim SOTA performance.
