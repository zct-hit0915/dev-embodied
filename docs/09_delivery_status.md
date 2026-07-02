# Delivery Status

This version is a complete tutorial deliverable:

- LeRobot/Anyverse inspection and subset creation
- robust state/action dataset loading
- optional real mp4 frame decoding
- single-camera and multi-camera image tensors
- ACT, Diffusion Policy, VLA, WAM, and JEPA-style modules
- MLP, ACT, diffusion, and autoregressive action heads
- single-process trainer and `torchrun` DDP support
- smoke tests, one-command smoke script, and quickstart examples

Known limits:

- real Qwen3-VL and WAN weights are still adapter placeholders
- no simulator rollout yet
- multi-camera fusion is mean-pooled image embeddings, kept simple for clarity
- multi-camera fusion also supports `concat` and `attention`; `mean` remains the default
- video decoding from OSS can be I/O bound; debug with `decode_video: false` first
