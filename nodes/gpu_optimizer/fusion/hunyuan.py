# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

"""Hunyuan video transformer and token refiner fusion."""

from . import _setup_pointwise
from ._verified import specs
from .flux import _residual_specs

_REFINER = '8d0047414e1bd9ba6061a4480bce0df7168740c5bcffcafc57fc659fcdb0b624'
def _refiner_forward(ops, ns, block, x, c, mask, transformer_options):
    attn_gate, ff_gate = block.adaLN_modulation(c).chunk(2, dim=1)
    projected = block.self_attn.qkv(block.norm1(x))
    layout = projected.reshape(projected.shape[0], projected.shape[1], 3, block.heads, -1)
    q, k, v = (ns['AttentionTensorContainer'](item) for item in layout.permute(2, 0, 3, 1, 4))
    del projected, layout
    attn = ns['optimized_attention'](
        q, k, v, block.heads, mask=mask, skip_reshape=True,
        preferred_attention=block.comfy_attention, transformer_options=transformer_options)
    x = ops.gated(x, block.self_attn.proj(attn), attn_gate.unsqueeze(1))
    return ops.gated(x, block.mlp(block.norm2(x)), ff_gate.unsqueeze(1))


def setup(model, root, device):
    from comfy.ldm.hunyuan_video import model as core
    from comfy.ldm.flux import layers

    if type(root) is not getattr(core, 'HunyuanVideo', None):
        return None, 'fusion=model unsupported'
    targets = specs(getattr(core, 'TokenRefinerBlock', None), 'forward', {_REFINER: _refiner_forward})
    return _setup_pointwise(model, root, device, 'Hunyuan fusion', targets + _residual_specs(layers))
