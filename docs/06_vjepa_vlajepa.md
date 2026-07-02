# V-JEPA 2 / VLA-JEPA Style

The local reference project at `/mnt/workspace/zct/vla_jepa_exp` contains VLA-JEPA scripts, configs, and run artifacts. Useful patterns observed:

- YAML configs define model, data, and trainer sections.
- LeRobot data loaders rely on `meta/info.json` and `delta_timestamps`.
- Run directories cache `config.yaml`, `summary.jsonl`, checkpoints, and dataset statistics.
- Qwen-VL, V-JEPA encoder, and action model are separate configuration blocks.

This project keeps the same conceptual split but implements a much smaller module:

- context encoder
- target encoder
- predictor
- latent MSE loss

It is a teaching scaffold, not a reproduction of the full VLA-JEPA training recipe.
