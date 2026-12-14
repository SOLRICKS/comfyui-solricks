# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

"""SD3 / SD3.5 MMDiT gated residual fusion."""

from . import _setup_pointwise
from ._verified import specs

_POST = 'b5b2f4471259c4bec2b5881e08c12d628b3fd71604c354e18d87f7752547843b'
_POST_X = '42eb790842a694409917627082ff5573a8ed8801e7f8c4ad3e15099d46697549'
def _feedforward(ops, ns, block, x, shift, scale, gate):
    norm = ns['modulate'](block.norm2(x), shift, scale)
    return ops.gated(x, gate.unsqueeze(1), block.mlp(norm))


def _post_attention(ops, ns, block, attn, x, gate_msa, shift_mlp, scale_mlp, gate_mlp):
    assert not block.pre_only
    x = ops.gated(x, gate_msa.unsqueeze(1), block.attn.post_attention(attn))
    return _feedforward(ops, ns, block, x, shift_mlp, scale_mlp, gate_mlp)


def _post_attention_x(ops, ns, block, attn, attn2, x, gate_msa,
                      shift_mlp, scale_mlp, gate_mlp, gate_msa2):
    assert not block.pre_only
    x = ns['gate_cat'](x, gate_msa, gate_msa2, block.attn.post_attention(attn),
                       block.attn2.post_attention(attn2))
    return _feedforward(ops, ns, block, x, shift_mlp, scale_mlp, gate_mlp)


def setup(model, root, device):
    from comfy.ldm.modules.diffusionmodules import mmdit as core

    if type(root) not in (getattr(core, 'OpenAISignatureMMDITWrapper', None), getattr(core, 'MMDiT', None)):
        return None, 'fusion=model unsupported'
    block = getattr(core, 'DismantledBlock', None)
    targets = specs(block, 'post_attention', {_POST: _post_attention})
    targets += specs(block, 'post_attention_x', {_POST_X: _post_attention_x})
    return _setup_pointwise(model, root, device, 'SD3 fusion', targets)
