# Diffusion Policy

Diffusion Policy treats an action chunk as the sample to denoise.

Training:

1. sample a clean action chunk
2. sample a diffusion timestep
3. add Gaussian noise with a DDPM schedule
4. predict the noise from noisy actions and observation condition
5. optimize noise prediction MSE

This tutorial version uses a compact Transformer encoder as the denoiser and a small timestep embedding.
