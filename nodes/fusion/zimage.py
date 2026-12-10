# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import torch.nn.functional as F

from . import _gated_residual, _scale, _setup_pointwise, _source_matches, _source_tree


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


_MODULATE = """
def modulate(x, scale, timestep_zero_index=None):
    if timestep_zero_index is None:
        return x * (1 + scale.unsqueeze(1))
    else:
        scale = (1 + scale.unsqueeze(1))
        actual_batch = scale.size(0) // 2
        slices = timestep_zero_index
        invert = invert_slices(timestep_zero_index, x.shape[1])
        for s in slices:
            x[:, s[0]:s[1]] *= scale[actual_batch:]
        for s in invert:
            x[:, s[0]:s[1]] *= scale[:actual_batch]
        return x
"""
_GATE = """
def apply_gate(gate, x, timestep_zero_index=None):
    if timestep_zero_index is None:
        return gate * x
    else:
        actual_batch = gate.size(0) // 2
        slices = timestep_zero_index
        invert = invert_slices(timestep_zero_index, x.shape[1])
        for s in slices:
            x[:, s[0]:s[1]] *= gate[actual_batch:]
        for s in invert:
            x[:, s[0]:s[1]] *= gate[:actual_batch]
        return x
"""
_BLOCK = """
def forward(self, x: torch.Tensor, x_mask: torch.Tensor, freqs_cis: torch.Tensor,
            adaln_input: Optional[torch.Tensor]=None, timestep_zero_index=None,
            transformer_options={}):
    if self.modulation:
        assert adaln_input is not None
        scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation(adaln_input).chunk(4, dim=1)
        x = x + apply_gate(gate_msa.unsqueeze(1).tanh(), self.attention_norm2(
            clamp_fp16(self.attention(
                modulate(self.attention_norm1(x), scale_msa, timestep_zero_index=timestep_zero_index),
                x_mask,
                freqs_cis,
                transformer_options=transformer_options,
            ))), timestep_zero_index=timestep_zero_index
        )
        x = x + apply_gate(gate_mlp.unsqueeze(1).tanh(), self.ffn_norm2(
            clamp_fp16(self.feed_forward(
                modulate(self.ffn_norm1(x), scale_mlp, timestep_zero_index=timestep_zero_index),
            ))), timestep_zero_index=timestep_zero_index
        )
    else:
        assert adaln_input is None
        x = x + self.attention_norm2(
            clamp_fp16(self.attention(
                self.attention_norm1(x),
                x_mask,
                freqs_cis,
                transformer_options=transformer_options,
            ))
        )
        x = x + self.ffn_norm2(
            self.feed_forward(
                self.ffn_norm1(x),
            )
        )
    return x
"""


def _gating(block, fusion, original, x1, x3):
    from comfy.ldm.lumina.model import clamp_fp16

    return clamp_fp16(fusion(0, lambda: F.silu(x1) * x3, x1, x3))


def _feed_forward_specs(core):
    if not _source_matches(getattr(core, "clamp_fp16", None), _source_tree(_CLAMP), core.__name__):
        return []
    return [(getattr(core, "FeedForward", None), "_forward_silu_gating", _GATING, _gating)]


def _block_specs(core):
    helpers = {"apply_gate": _GATE, "modulate": _MODULATE, "clamp_fp16": _CLAMP}
    native = {name: getattr(core, name, None) for name in helpers}
    if not all(_source_matches(native[name], _source_tree(source), core.__name__)
               for name, source in helpers.items()):
        return []

    def forward(block, fusion, original, x, x_mask, freqs_cis, adaln_input=None,
                timestep_zero_index=None, transformer_options={}):
        # Reference/prefix modulation can mutate slices; retain its native path.
        if (not block.modulation or timestep_zero_index is not None
                or any(original.__globals__.get(name) is not fn for name, fn in native.items())):
            return original(block, x, x_mask, freqs_cis, adaln_input,
                            timestep_zero_index=timestep_zero_index, transformer_options=transformer_options)
        assert adaln_input is not None
        scale_msa, gate_msa, scale_mlp, gate_mlp = block.adaLN_modulation(adaln_input).chunk(4, dim=1)
        gate = gate_msa.unsqueeze(1).tanh()
        hidden = block.attention_norm2(native["clamp_fp16"](block.attention(
            _scale(fusion, block.attention_norm1(x), scale_msa.unsqueeze(1)),
            x_mask, freqs_cis, transformer_options=transformer_options)))
        x = _gated_residual(fusion, x, gate, hidden)
        del gate, hidden
        gate = gate_mlp.unsqueeze(1).tanh()
        hidden = block.ffn_norm2(native["clamp_fp16"](block.feed_forward(
            _scale(fusion, block.ffn_norm1(x), scale_mlp.unsqueeze(1)))))
        return _gated_residual(fusion, x, gate, hidden)

    return [(getattr(core, "JointTransformerBlock", None), "forward", _BLOCK, forward,
             lambda block: bool(block.modulation))]


def setup(model, root, device):
    from comfy.ldm.lumina import model as core

    if type(root) not in (getattr(core, "NextDiT", None), getattr(core, "NextDiTPixelSpace", None)):
        return None, "fusion=model unsupported"
    return _setup_pointwise(model, root, device, "Z-Image / Lumina fusion",
                            _feed_forward_specs(core) + _block_specs(core))
