# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import torch.nn.functional as F

from . import _setup_pointwise


_GEGLU = """
def forward(self, x):
    x, gate = self.proj(x).chunk(2, dim=-1)
    return x * F.gelu(gate)
"""


def _geglu(block, fusion, original, x):
    value, gate = block.proj(x).chunk(2, dim=-1)
    return fusion(1, lambda: value * F.gelu(gate), gate, value)


def setup(model, root, device):
    from comfy.ldm.modules import attention
    from comfy.ldm.modules.diffusionmodules import openaimodel

    if type(root) is not getattr(openaimodel, "UNetModel", None):
        return None, "fusion=model unsupported"
    return _setup_pointwise(model, root, device, "U-Net GEGLU", [
        (getattr(attention, "GEGLU", None), "forward", _GEGLU, _geglu),
    ])
