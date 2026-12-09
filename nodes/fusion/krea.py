# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import torch.nn.functional as F

from . import _setup_pointwise


_SWIGLU = """
def forward(self, x):
    return self.down(F.silu(self.gate(x)).mul_(self.up(x)))
"""


def _swiglu(block, fusion, original, x):
    gate, value = block.gate(x), block.up(x)
    return block.down(fusion(0, lambda: F.silu(gate).mul_(value), gate, value))


def setup(model, root, device):
    from comfy.ldm.krea2 import model as core

    if type(root) is not getattr(core, "SingleStreamDiT", None):
        return None, "fusion=model unsupported"
    return _setup_pointwise(model, root, device, "Krea 2 SwiGLU", [
        (getattr(core, "SwiGLU", None), "forward", _SWIGLU, _swiglu),
    ])
