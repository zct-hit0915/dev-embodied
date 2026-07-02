# VLA

The VLA path follows a StarVLA-like shape:

- vision encoder
- language encoder or VLM adapter
- state projection
- multimodal fusion
- action head

`Qwen3VLAdapter` keeps the future real-model interface but defaults to a tiny mock encoder. The action head can be `mlp`, `act`, `diffusion`, or `autoregressive`.
