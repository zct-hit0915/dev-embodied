import torch

from deve.models.action_heads import ACTActionHead, AutoregressiveActionHead, DiffusionActionHead, MLPActionHead
from deve.models.vision import MultiCameraFusion, Qwen3VLAdapter
from deve.models.wam import WANAdapter


def test_action_heads_shapes():
    cond = torch.randn(2, 64)
    target = torch.randn(2, 5, 7)
    assert MLPActionHead(64, 7, 5, 64)(cond).shape == (2, 5, 7)
    assert ACTActionHead(64, 7, 5, 64)(cond).shape == (2, 5, 7)
    assert AutoregressiveActionHead(64, 7, 5, 64)(cond, target).shape == (2, 5, 7)
    t = torch.randint(0, 10, (2,))
    assert DiffusionActionHead(64, 7, 5, 64)(target, t, cond).shape == (2, 5, 7)


def test_multicamera_fusion_modes():
    x = torch.randn(2, 3, 32)
    for mode in ["mean", "concat", "attention"]:
        y = MultiCameraFusion(32, mode=mode, max_views=4)(x)
        assert y.shape == (2, 32)


def test_real_adapters_fallback():
    qwen = Qwen3VLAdapter(hidden_dim=32, model_name_or_path="/missing/qwen", load_real_model=True)
    assert not qwen.using_real_model
    assert "fallback" in qwen.real_status
    wan = WANAdapter(hidden_dim=32, model_name_or_path="/missing/wan", load_real_model=True)
    assert wan.real_model is None
    assert "fallback" in wan.real_status
