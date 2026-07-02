"""Closed-loop rollout helpers."""

from __future__ import annotations

import numpy as np
import torch


def rollout_policy(policy, env, episodes: int = 4, device: str = "cpu", action_horizon: int = 20) -> dict:
    """Run a policy in a small closed-loop env.

    The policy predicts an action chunk; this function executes only the first
    action and replans every step, mirroring receding-horizon robot control.
    """
    device_t = torch.device(device)
    policy = policy.to(device_t)
    policy.eval()
    returns, lengths, successes, final_distances = [], [], [], []
    for _ in range(episodes):
        obs = env.reset()
        total = 0.0
        done = False
        steps = 0
        info = {}
        while not done:
            batch = {
                "image": torch.tensor(obs["image"], dtype=torch.float32, device=device_t).unsqueeze(0),
                "state": torch.tensor(obs["state"], dtype=torch.float32, device=device_t).unsqueeze(0),
                "text": [obs["text"]],
                "actions": torch.zeros(1, action_horizon, env.action_dim, device=device_t),
                "next_state": torch.tensor(obs["state"], dtype=torch.float32, device=device_t).unsqueeze(0),
            }
            with torch.no_grad():
                out = policy(batch)
            action = out.get("actions")
            if action is None and hasattr(policy, "sample"):
                action = policy.sample(batch)
            if action is None:
                action_np = np.zeros(env.action_dim, dtype=np.float32)
            else:
                action_np = action[0, 0].detach().cpu().numpy()
            obs, reward, done, info = env.step(action_np)
            total += reward
            steps += 1
        returns.append(total)
        lengths.append(steps)
        successes.append(float(info.get("success", False)))
        final_distances.append(float(info.get("distance", 0.0)))
    return {
        "episodes": episodes,
        "return_mean": float(np.mean(returns)),
        "length_mean": float(np.mean(lengths)),
        "success_rate": float(np.mean(successes)),
        "final_distance_mean": float(np.mean(final_distances)),
    }
