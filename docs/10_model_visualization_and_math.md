# Model Visualization And Math

This page collects the core structures, formulas, and the smallest code slices
needed to understand the project.

## ACT

```mermaid
flowchart LR
  I[image: BxVx3xHxW] --> CNN[SimpleCNN + camera fusion]
  S[state: BxDs] --> SP[State projection]
  T[text prompt] --> TE[TinyText/Qwen3-VL]
  CNN --> F[Fusion MLP]
  SP --> F
  TE --> F
  F --> D[Transformer decoder queries]
  D --> A[action chunk: BxHxDa]
```

ACT predicts a future chunk:

```math
\hat{A}_{t:t+H-1} = f_\theta(o_t, s_t, l)
```

Behavior cloning loss:

```math
\mathcal{L}_{ACT} =
\frac{1}{B H D_a}\sum_{b,h,d}
(\hat{a}_{b,h,d} - a_{b,h,d})^2
```

Key code:

```python
memory = self.cond_proj(cond).unsqueeze(1)  # [B, 1, D]
query = self.query.expand(cond.shape[0], -1, -1)  # [B, H, D]
x = self.decoder(query, memory)
actions = self.out(x)  # [B, H, action_dim]
```

## Diffusion Policy

```mermaid
flowchart LR
  A0[clean action chunk a0] --> Noise[add DDPM noise]
  T[timestep t] --> Noise
  Obs[image/state/text condition] --> C[condition encoder]
  Noise --> Den[Denoiser Transformer]
  C --> Den
  T --> Den
  Den --> E[predicted noise eps_hat]
```

Forward noising:

```math
a_t = \sqrt{\bar{\alpha}_t} a_0 +
\sqrt{1-\bar{\alpha}_t}\epsilon,\quad
\epsilon \sim \mathcal{N}(0, I)
```

Training loss:

```math
\mathcal{L}_{DP} =
\mathbb{E}_{t,\epsilon}
\left[\|\epsilon_\theta(a_t,t,c)-\epsilon\|_2^2\right]
```

Key code:

```python
t = torch.randint(0, T, (B,), device=actions.device)
noise = torch.randn_like(actions)
noisy = scheduler.add_noise(actions, noise, t)
pred_noise = denoiser(noisy, t, cond)
loss = F.mse_loss(pred_noise, noise)
```

## VLA And WAM

```mermaid
flowchart LR
  Img[multi-camera images] --> VLM[Qwen3-VL adapter or tiny fallback]
  Lang[language] --> VLM
  State[state] --> Fuse[VLA fusion]
  VLM --> Fuse
  Fuse --> Head[MLP/ACT/DP/AR action head]
  Head --> Actions[action chunk]
  Fuse --> WM[latent world model]
  Actions --> WM
  WM --> Future[predicted future latent]
```

WAM auxiliary prediction:

```math
\hat{z}_{t+1} = g_\phi(z_t, A_{t:t+H-1})
```

Combined loss:

```math
\mathcal{L}_{WAM}
= \mathcal{L}_{action}
+ \lambda \|\hat{z}_{t+1} - z_{t+1}\|_2^2
```

## Multi-Camera Fusion

Given per-camera embeddings `x in [B,V,D]`:

```python
mean:      z = x.mean(dim=1)
concat:    z = Linear(flatten(pad_to_max_views(x)))
attention: z = Attention(query, key=x, value=x)
```

The default remains `mean` for speed. Use `camera_fusion: attention` to enable
learned view weighting.

## Qwen3-VL Adapter

`Qwen3VLAdapter` has two modes:

- `load_real_model: false`: tiny CNN + hash text encoder, used by smoke tests.
- `load_real_model: true`: local `AutoProcessor` + `AutoModelForImageTextToText`
  from `model_name_or_path`; failures automatically fallback to tiny mode.

This keeps the tutorial runnable while preserving a real VLM integration point.
