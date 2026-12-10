# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

"""LTX video and audio-video pointwise modulation."""

import importlib

from . import _setup_pointwise
from ._verified import specs

_VIDEO = 'c372fc07d6f345286a073844b53b4ada2e3c705099500d61e300415bbb35e5fc'
_LEGACY = '211a9873949f3ed496f164cc9711df08ef5b6b8e39b3d99ac1058b0c5b62e155'
_AV = '8820d19e95bd3205c05022a93fc361c6dcd3878a646902f2d61f9842c0e405c3'

_MLP = ('torch.addcmul(y, y, scale_mlp).add_(shift_mlp)',
        '_solricks_fusion_ops.scale_shift_addcmul(y, scale_mlp, shift_mlp)', 1)
_CURRENT_EDITS = [_MLP,
    ('x += self.attn1(norm_x, pe=pe, mask=self_attention_mask, transformer_options=transformer_options) * gate_msa',
     'x = _solricks_fusion_ops.gated_inplace(x, self.attn1(norm_x, pe=pe, mask=self_attention_mask, transformer_options=transformer_options), gate_msa)', 1)]
_LEGACY_EDITS = [_MLP,
    ('torch.addcmul(attn1_input, attn1_input, scale_msa).add_(shift_msa)',
     '_solricks_fusion_ops.scale_shift_addcmul(attn1_input, scale_msa, shift_msa)', 1)]
_AV_EDITS = [
    ('comfy.ldm.common_dit.rms_norm(ax) * (1 + ascale_msa) + ashift_msa',
     '_solricks_fusion_ops.scale_shift(comfy.ldm.common_dit.rms_norm(ax), ascale_msa, ashift_msa)', 1),
    ('ax_norm3 * (1 + scale_ca_audio_hidden_states_a2v) + shift_ca_audio_hidden_states_a2v',
     '_solricks_fusion_ops.scale_shift(ax_norm3, scale_ca_audio_hidden_states_a2v, shift_ca_audio_hidden_states_a2v)', 1),
    ('ax_norm3 * (1 + scale_ca_audio_hidden_states_v2a) + shift_ca_audio_hidden_states_v2a',
     '_solricks_fusion_ops.scale_shift(ax_norm3, scale_ca_audio_hidden_states_v2a, shift_ca_audio_hidden_states_v2a)', 1),
    ('comfy.ldm.common_dit.rms_norm(ax) * (1 + ascale_mlp) + ashift_mlp',
     '_solricks_fusion_ops.scale_shift(comfy.ldm.common_dit.rms_norm(ax), ascale_mlp, ashift_mlp)', 1),
]


def setup(model, root, device):
    module = type(root).__module__
    if module not in ('comfy.ldm.lightricks.model', 'comfy.ldm.lightricks.av_model'):
        return None, 'fusion=model unsupported'
    core = importlib.import_module(module)
    if module.endswith('.av_model') and type(root) is getattr(core, 'LTXAVModel', None):
        targets = specs(getattr(core, 'BasicAVTransformerBlock', None), 'forward', {_AV: _AV_EDITS})
        return _setup_pointwise(model, root, device, 'LTX AV fusion', targets)
    if module.endswith('.model') and type(root) is getattr(core, 'LTXVModel', None):
        targets = specs(getattr(core, 'BasicTransformerBlock', None), 'forward',
                        {_VIDEO: _CURRENT_EDITS, _LEGACY: _LEGACY_EDITS})
        return _setup_pointwise(model, root, device, 'LTX video fusion', targets)
    return None, 'fusion=model unsupported'
