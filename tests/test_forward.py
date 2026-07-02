import torch

from deve.models.act import ACTPolicy
from deve.models.diffusion_policy import DiffusionPolicy
from deve.models.vla import VLAPolicy
from deve.models.wam import WAMPolicy
from deve.eval import PointReachEnv, rollout_policy


def batch():
    return {
        "image": torch.zeros(2, 3, 32, 32),
        "state": torch.randn(2, 14),
        "actions": torch.randn(2, 6, 14),
        "next_state": torch.randn(2, 14),
        "text": ["pick object", "pick object"],
    }


def multiview_batch():
    b = batch()
    b["image"] = torch.zeros(2, 3, 3, 32, 32)
    return b


def cfg(model_type="act"):
    return {
        "model_type": model_type,
        "action_dim": 14,
        "state_dim": 14,
        "image_size": 32,
        "action_horizon": 6,
        "hidden_dim": 64,
        "num_layers": 1,
        "num_heads": 4,
        "action_head": "act",
        "train": {"batch_size": 2},
    }


def test_model_forward_losses():
    for cls, name in [(ACTPolicy, "act"), (DiffusionPolicy, "dp"), (VLAPolicy, "vla"), (WAMPolicy, "wam")]:
        out = cls(cfg(name))(batch())
        assert "loss" in out
        assert torch.isfinite(out["loss"])


def test_act_multiview_forward():
    out = ACTPolicy(cfg("act"))(multiview_batch())
    assert torch.isfinite(out["loss"])


def test_toy_rollout():
    model = ACTPolicy(cfg("act"))
    env = PointReachEnv(state_dim=14, action_dim=14, max_steps=3)
    metrics = rollout_policy(model, env, episodes=1, action_horizon=6)
    assert metrics["episodes"] == 1
    assert "success_rate" in metrics
