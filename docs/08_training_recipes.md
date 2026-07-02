# Training Recipes

Check environment:

```bash
python scripts/sanity_check_env.py
```

Single-card smoke test:

```bash
python scripts/smoke_all.py --data-root data_subset

CUDA_VISIBLE_DEVICES=0 python scripts/train_act.py \
  --config configs/model/act.yaml \
  --data-root data_subset \
  --max-steps 20 \
  --device auto
```

Batch size guidance:

- start with `--batch-size 2` or `4` for VLA/WAM debug
- increase after checking memory
- enable mixed precision in config only after the full precision smoke test passes

4 PPU template:

```bash
torchrun --nproc_per_node=4 scripts/train_act.py \
  --config configs/model/act.yaml \
  --data-root data_subset \
  --max-steps 1000 \
  --device auto
```

The first release keeps the trainer simple; DDP wrapping is the next training-system task.

DDP is now wired for `torchrun`. In CPU-only environments this uses the `gloo`
backend; on CUDA/PPU-visible nodes it uses `nccl`.

Multi-camera visual smoke:

```bash
python scripts/visualize_episode.py \
  --data-root /mnt/oss_data/anyverse_robochallenge/ \
  --decode-video \
  --image-key all \
  --out outputs/debug_multiview_head.jpg
```

Optional real adapter checks:

```bash
python scripts/check_real_adapters.py

# Heavy: actually instantiate the local Qwen3-VL 2B weights.
python scripts/check_real_adapters.py --load-qwen
```
