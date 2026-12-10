# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

"""Hunyuan video transformer and token refiner fusion."""

from . import _setup_pointwise
from ._verified import specs
from .flux import _residual_specs

_REFINER = '8d0047414e1bd9ba6061a4480bce0df7168740c5bcffcafc57fc659fcdb0b624'
_EDITS = [
    ('x + self.self_attn.proj(attn) * mod1.unsqueeze(1)',
     '_solricks_fusion_ops.gated(x, self.self_attn.proj(attn), mod1.unsqueeze(1))', 1),
    ('x + self.mlp(self.norm2(x)) * mod2.unsqueeze(1)',
     '_solricks_fusion_ops.gated(x, self.mlp(self.norm2(x)), mod2.unsqueeze(1))', 1),
]


def setup(model, root, device):
    from comfy.ldm.hunyuan_video import model as core
    from comfy.ldm.flux import layers

    if type(root) is not getattr(core, 'HunyuanVideo', None):
        return None, 'fusion=model unsupported'
    targets = specs(getattr(core, 'TokenRefinerBlock', None), 'forward', {_REFINER: _EDITS})
    return _setup_pointwise(model, root, device, 'Hunyuan fusion', targets + _residual_specs(layers))
