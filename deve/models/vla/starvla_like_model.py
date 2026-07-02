"""Naming shim for StarVLA-like experiments."""

from __future__ import annotations

from .model import VLAPolicy


class StarVLALikePolicy(VLAPolicy):
    """Same implementation as VLAPolicy, named to make design comparisons explicit."""
