# Overview

`dev-embodied` breaks embodied learning into small modules:

- data inspection and subset creation
- behavior cloning with ACT
- diffusion-based action prediction
- vision-language-action fusion
- latent world-model auxiliary training
- JEPA-style representation pretraining

The first version favors runnable smoke tests over full performance. State/action parquet fields are enough to test every training path; video decoding and large model loading are explicit extension points.
