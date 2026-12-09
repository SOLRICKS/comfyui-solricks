# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import torch.nn.functional as F

from . import _setup_pointwise, _source_matches, _source_tree


_GATING = """
def _forward_silu_gating(self, x1, x3):
    return clamp_fp16(F.silu(x1) * x3)
"""
_CLAMP = """
def clamp_fp16(x):
    if x.dtype == torch.float16:
        return torch.nan_to_num(x, nan=0.0, posinf=65504, neginf=-65504)
    return x
"""


def _gating(block, fusion, original, x1, x3):
    from comfy.ldm.lumina.model import clamp_fp16

    return clamp_fp16(fusion(0, lambda: F.silu(x1) * x3, x1, x3))


def _feed_forward_specs(core):
    if not _source_matches(getattr(core, "clamp_fp16", None), _source_tree(_CLAMP), core.__name__):
        return []
    return [(getattr(core, "FeedForward", None), "_forward_silu_gating", _GATING, _gating)]


def setup(model, root, device):
    from comfy.ldm.lumina import model as core

    if type(root) is not getattr(core, "NextDiT", None):
        return None, "fusion=model unsupported"
    return _setup_pointwise(model, root, device, "Z-Image / Lumina SwiGLU", _feed_forward_specs(core))
