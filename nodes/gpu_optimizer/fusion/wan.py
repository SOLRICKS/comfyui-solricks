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


def _current_edits():
    return [(f'modulate(x, self.norm{n}, e[{i}], e[{i+1}])',
             f'_solricks_fusion_ops.wan_modulate(modulate, repeat_e, comfy.model_management, x, self.norm{n}, e[{i}], e[{i+1}])', 1)
            for n, i in ((1, 0), (2, 3))]


def _legacy_edits():
    return [(f'torch.addcmul(repeat_e(e[{i}], x), self.norm{n}(x), 1 + repeat_e(e[{i+1}], x))',
             f'_solricks_fusion_ops.addcmul_mod(repeat_e(e[{i}], x), self.norm{n}(x), repeat_e(e[{i+1}], x))', 1)
            for n, i in ((1, 0), (2, 3))]


def setup(model, root, device):
    from comfy.ldm.wan import model as core

    if type(root) is not getattr(core, 'WanModel', None):
        return None, 'fusion=model unsupported'
    block = getattr(core, 'WanAttentionBlock', None)
    current = specs(block, 'forward', {_CURRENT: _current_edits()},
                    (('repeat_e', _REPEAT), ('modulate', _MODULATE)))
    legacy = specs(block, 'forward', {_LEGACY: _legacy_edits()}, (('repeat_e', _REPEAT),))
    return _setup_pointwise(model, root, device, 'WAN fusion', current + legacy)
