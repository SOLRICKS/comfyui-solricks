# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import torch

from . import _gated_residual, _setup_pointwise
from .zimage import _feed_forward_specs


# Reference forward from ComfyUI 0f05af6c1.
_BLOCK = "sha256:4750ce3d28234031a78ffe0622ce7b72b8b05a54f1d6f242db3cb63801c31aa6"


def _block(block, fusion, original, x, attn_mask, freqs_cis, adaln_input, transformer_options={}):
    mod = block.adaln_modulation(adaln_input)
    scale_msa, gate_msa, scale_mlp, gate_mlp = mod.chunk(4, dim=-1)
    gate_msa = torch.tanh(gate_msa)
    gate_mlp = torch.tanh(gate_mlp)
    scale_msa = 1.0 + scale_msa
    scale_mlp = 1.0 + scale_mlp

    attn_out = block.attention(block.attention_norm1(x) * scale_msa, attn_mask, freqs_cis, transformer_options=transformer_options)
    x = _gated_residual(fusion, x, gate_msa, block.attention_norm2(attn_out))
    return _gated_residual(fusion, x, gate_mlp, block.ffn_norm2(block.feed_forward(block.ffn_norm1(x) * scale_mlp)))


def setup(model, root, device):
    from comfy.ldm.ideogram4 import model as core
    from comfy.ldm.lumina import model as lumina

    if type(root) not in (getattr(core, "Ideogram4Transformer", None),
                          getattr(core, "Ideogram4Transformer2DModel", None)):
        return None, "fusion=model unsupported"
    return _setup_pointwise(model, root, device, "Ideogram 4 fusion", _feed_forward_specs(lumina) + [
        (getattr(core, "Ideogram4TransformerBlock", None), "forward", _BLOCK, _block),
    ])
