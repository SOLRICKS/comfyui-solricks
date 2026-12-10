# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import torch.nn.functional as F

from . import _gated_residual, _scale_shift, _setup_pointwise


_SWIGLU = """
def forward(self, x):
    return self.down(F.silu(self.gate(x)).mul_(self.up(x)))
"""


def _swiglu(block, fusion, original, x):
    gate, value = block.gate(x), block.up(x)
    return block.down(fusion(0, lambda: F.silu(gate).mul_(value), gate, value))


# Reference forward from ComfyUI 0f05af6c1.
_BLOCK = "sha256:772c2150382a65828b27e80c2e56bcfb2201b95a7fcc0515c20824d190146936"


def _block(block, fusion, original, x, vec, freqs, mask=None, timestep_zero_index=None, transformer_options={}):
    if timestep_zero_index is not None:
        return original(block, x, vec, freqs, mask, timestep_zero_index, transformer_options)
    prescale, preshift, pregate, postscale, postshift, postgate = block.mod(vec)
    hidden = block.attn(_scale_shift(fusion, block.prenorm(x), prescale, preshift),
                        freqs, mask, transformer_options=transformer_options)
    x = _gated_residual(fusion, x, pregate, hidden)
    del hidden
    hidden = block.mlp(_scale_shift(fusion, block.postnorm(x), postscale, postshift))
    return _gated_residual(fusion, x, postgate, hidden)


def setup(model, root, device):
    from comfy.ldm.krea2 import model as core

    if type(root) is not getattr(core, "SingleStreamDiT", None):
        return None, "fusion=model unsupported"
    return _setup_pointwise(model, root, device, "Krea 2 fusion", [
        (getattr(core, "SwiGLU", None), "forward", _SWIGLU, _swiglu),
        (getattr(core, "SingleStreamBlock", None), "forward", _BLOCK, _block),
    ])
