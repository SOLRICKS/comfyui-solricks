# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

"""SD3 / SD3.5 MMDiT gated residual fusion."""

from . import _setup_pointwise
from ._verified import specs

_POST = 'b5b2f4471259c4bec2b5881e08c12d628b3fd71604c354e18d87f7752547843b'
_POST_X = '42eb790842a694409917627082ff5573a8ed8801e7f8c4ad3e15099d46697549'
_MLP = ('x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))',
        '_solricks_fusion_ops.gated(x, gate_mlp.unsqueeze(1), self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp)))', 1)
_GATE = ('x + gate_msa.unsqueeze(1) * self.attn.post_attention(attn)',
         '_solricks_fusion_ops.gated(x, gate_msa.unsqueeze(1), self.attn.post_attention(attn))', 1)


def setup(model, root, device):
    from comfy.ldm.modules.diffusionmodules import mmdit as core

    if type(root) not in (getattr(core, 'OpenAISignatureMMDITWrapper', None), getattr(core, 'MMDiT', None)):
        return None, 'fusion=model unsupported'
    block = getattr(core, 'DismantledBlock', None)
    targets = specs(block, 'post_attention', {_POST: [_GATE, _MLP]})
    targets += specs(block, 'post_attention_x', {_POST_X: [_MLP]})
    return _setup_pointwise(model, root, device, 'SD3 fusion', targets)
