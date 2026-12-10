# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

"""NVIDIA Cosmos Predict2 modulation on packed video views."""

from . import _setup_pointwise
from ._verified import specs

_BLOCK = '17b169e1ddebb74493472fbb99de21699e0d82b845a5b856b37710bc628a4a76'
_EDITS = [('_norm_layer(_x_B_T_H_W_D) * (1 + _scale_B_T_1_1_D) + _shift_B_T_1_1_D',
           '_solricks_fusion_ops.cosmos_mod(_norm_layer(_x_B_T_H_W_D), _scale_B_T_1_1_D, _shift_B_T_1_1_D)', 1)]


def setup(model, root, device):
    from comfy.ldm.cosmos import predict2 as core

    if type(root) is not getattr(core, 'MiniTrainDIT', None):
        return None, 'fusion=model unsupported'
    targets = specs(getattr(core, 'Block', None), 'forward', {_BLOCK: _EDITS})
    return _setup_pointwise(model, root, device, 'Cosmos Predict2 fusion', targets)
