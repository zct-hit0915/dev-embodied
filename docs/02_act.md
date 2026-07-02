# ACT

ACT predicts a chunk of future actions instead of one action at a time.

In this project:

- image, state, and text are encoded into one condition vector
- a small Transformer decoder owns `action_horizon` learnable queries
- each query predicts one future action
- loss is MSE or L1 over `[batch, horizon, action_dim]`

Action chunking reduces short-horizon compounding error and makes policy inference smoother: execute part of the predicted chunk, then replan.
