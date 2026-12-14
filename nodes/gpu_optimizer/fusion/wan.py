# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

"""WAN 2.1 / 2.2 AdaLN pointwise fusion."""

from . import _setup_pointwise
from ._verified import specs

_REPEAT = ('0fa5d41e94413bf4faa5aac37c5275d22cb42f29ebc95a41b7df902dca54e956',)
_MODULATE = ('48c727cc5bab756b61c3f4b3957329288602a4bd0302af2220d65aa3f2df3088',)
_CURRENT = '4dc8fcb727f9e6367f7e37c39cee773694354729d5eefb5537ac8a3d435c6717'
_LEGACY = 'b222d2f17f1bb330f58891e59e8fd420657f865f020b5b472d261ebe501ca0fd'


def _forward(ops, ns, block, x, e, freqs, context, context_img_len, transformer_options, current):
    patches = transformer_options.get('patches', {}) if current else {}
    management = ns['comfy'].model_management
    repeat = ns['repeat_e']
    modulation = management.cast_to(block.modulation, dtype=x.dtype, device=x.device)
    values = ((modulation + e).chunk(6, dim=1) if e.ndim < 4
              else (modulation.unsqueeze(0) + e).unbind(2))
    del modulation, e

    def modulate(value, norm, offset):
        shift, scale = values[offset:offset + 2]
        if current:
            return ops.wan_modulate(ns['modulate'], repeat, management, value, norm, shift, scale)
        return ops.addcmul_mod(repeat(shift, value), norm(value), repeat(scale, value))

    x = x.contiguous()
    attn = block.self_attn(modulate(x, block.norm1, 0), freqs, transformer_options=transformer_options)
    x = ns['torch'].addcmul(x, attn, repeat(values[2], x))
    del attn
    x = x + block.cross_attn(block.norm3(x), context, context_img_len=context_img_len,
                             transformer_options=transformer_options)
    if current:
        for patch in patches.get('attn2_patch', ()):
            x = patch({'x': x, 'transformer_options': transformer_options})
    return ns['torch'].addcmul(x, block.ffn(modulate(x, block.norm2, 3)), repeat(values[5], x))


def _current_forward(ops, ns, block, x, e, freqs, context, context_img_len, transformer_options):
    return _forward(ops, ns, block, x, e, freqs, context, context_img_len, transformer_options, True)


def _legacy_forward(ops, ns, block, x, e, freqs, context, context_img_len, transformer_options):
    return _forward(ops, ns, block, x, e, freqs, context, context_img_len, transformer_options, False)


def setup(model, root, device):
    from comfy.ldm.wan import model as core

    if type(root) is not getattr(core, 'WanModel', None):
        return None, 'fusion=model unsupported'
    block = getattr(core, 'WanAttentionBlock', None)
    current = specs(block, 'forward', {_CURRENT: _current_forward},
                    (('repeat_e', _REPEAT), ('modulate', _MODULATE)))
    legacy = specs(block, 'forward', {_LEGACY: _legacy_forward}, (('repeat_e', _REPEAT),))
    return _setup_pointwise(model, root, device, 'WAN fusion', current + legacy)
