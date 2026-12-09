# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import torch
import torch.nn.functional as F

from . import _setup_pointwise


_MODULATE = """
def _modulate(self, x: torch.Tensor, mod_params: torch.Tensor, timestep_zero_index=None) -> Tuple[torch.Tensor, torch.Tensor]:
    shift, scale, gate = torch.chunk(mod_params, 3, dim=-1)
    if timestep_zero_index is not None:
        actual_batch = shift.size(0) // 2
        shift, shift_0 = shift[:actual_batch], shift[actual_batch:]
        scale, scale_0 = scale[:actual_batch], scale[actual_batch:]
        gate, gate_0 = gate[:actual_batch], gate[actual_batch:]
        reg = torch.addcmul(shift.unsqueeze(1), x[:, :timestep_zero_index], 1 + scale.unsqueeze(1))
        zero = torch.addcmul(shift_0.unsqueeze(1), x[:, timestep_zero_index:], 1 + scale_0.unsqueeze(1))
        return torch.cat((reg, zero), dim=1), (gate.unsqueeze(1), gate_0.unsqueeze(1))
    else:
        return torch.addcmul(shift.unsqueeze(1), x, 1 + scale.unsqueeze(1)), gate.unsqueeze(1)
"""
_SWIGLU = """
def forward(self, x):
    if self.fused:
        return comfy.ops.linear_input_act(self.out, self.gate_up(x), "swiglu")
    return self.out(F.silu(self.gate_layer(x)) * self.proj(x))
"""


def _modulate(block, fusion, original, x, mod_params, timestep_zero_index=None):
    if (timestep_zero_index is not None or x.ndim != 3 or mod_params.ndim != 2
            or mod_params.shape != (x.shape[0], 3 * x.shape[-1])):
        return original(block, x, mod_params, timestep_zero_index)
    shift, scale, gate = (t.unsqueeze(1) for t in mod_params.chunk(3, dim=-1))
    out = fusion(2, lambda: torch.addcmul(shift, x, 1 + scale), x, scale, shift)
    return out, gate


def _swiglu(block, fusion, original, x):
    if block.fused:
        return original(block, x)
    gate, value = block.gate_layer(x), block.proj(x)
    return block.out(fusion(0, lambda: F.silu(gate) * value, gate, value))


def setup(model, root, device):
    if type(root).__module__ == "comfy.ldm.qwen_image21.model":
        from comfy.ldm.qwen_image21 import model as core

        if type(root) is not getattr(core, "QwenImage21Transformer2DModel", None):
            return None, "fusion=model unsupported"
        return _setup_pointwise(model, root, device, "Qwen-Image 2.1 SwiGLU", [
            (getattr(core, "SwiGLUFeedForward", None), "forward", _SWIGLU, _swiglu,
             lambda block: getattr(block, "fused", True) is False),
        ])
    from comfy.ldm.qwen_image import model as core

    if type(root) is not getattr(core, "QwenImageTransformer2DModel", None):
        return None, "fusion=model unsupported"
    return _setup_pointwise(model, root, device, "Qwen-Image modulation", [
        (getattr(core, "QwenImageTransformerBlock", None), "_modulate", _MODULATE, _modulate),
    ])
