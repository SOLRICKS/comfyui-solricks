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

def _rms(comfy, x):
    return comfy.ldm.common_dit.rms_norm(x)


def _video_norm(comfy, x, scale, shift):
    if comfy.model_management.in_training:
        return _rms(comfy, x) * (1 + scale) + shift
    return comfy.quant_ops.ck.rms_adaln(x, scale, shift)


def _video_values(block, x, timestep, selection):
    table = block.scale_shift_table
    values = timestep.reshape(x.shape[0], timestep.shape[1], table.shape[0], -1)
    return (table[None, None, selection].to(device=x.device, dtype=x.dtype)
            + values[:, :, selection, :]).unbind(dim=2)


def _video_forward(ops, ns, block, x, context, attention_mask, timestep, pe,
                   transformer_options, self_attention_mask, prompt_timestep):
    comfy = ns['comfy']
    shift, scale, gate, ff_shift, ff_scale, ff_gate = _video_values(block, x, timestep, slice(0, 6))
    norm = _video_norm(comfy, x, scale, shift)
    x = ops.gated_inplace(x, block.attn1(norm, pe=pe, mask=self_attention_mask,
                                       transformer_options=transformer_options), gate)
    if block.cross_attention_adaln:
        q_shift, q_scale, q_gate = _video_values(block, x, timestep, slice(6, 9))
        x += ns['apply_cross_attention_adaln'](
            x, context, block.attn2, q_shift, q_scale, q_gate,
            block.prompt_scale_shift_table, prompt_timestep, attention_mask, transformer_options)
    else:
        x += block.attn2(x, context=context, mask=attention_mask, transformer_options=transformer_options)
    y = ops.scale_shift_addcmul(_rms(comfy, x), ff_scale, ff_shift)
    x.addcmul_(block.ff(y), ff_gate)
    return x


def _legacy_forward(ops, ns, block, x, context, attention_mask, timestep, pe, transformer_options):
    comfy = ns['comfy']
    shift, scale, gate, ff_shift, ff_scale, ff_gate = _video_values(block, x, timestep, slice(None))
    norm = ops.scale_shift_addcmul(_rms(comfy, x), scale, shift)
    x.addcmul_(block.attn1(norm, pe=pe, transformer_options=transformer_options), gate)
    del norm
    x += block.attn2(x, context=context, mask=attention_mask, transformer_options=transformer_options)
    y = ops.scale_shift_addcmul(_rms(comfy, x), ff_scale, ff_shift)
    x.addcmul_(block.ff(y), ff_gate)
    return x


def _av_attention(block, x, table, timestep, context, pe, prompt_timestep,
                  attn1, attn2, prompt_table_name, normalize, attention_mask, options, **self_attn_kwargs):
    shift, scale = block.get_ada_values(table, x.shape[0], timestep, slice(0, 2))
    norm = normalize(x, scale, shift)
    del shift, scale
    result = attn1(norm, pe=pe, transformer_options=options, **self_attn_kwargs)
    del norm
    gate = block.get_ada_values(table, x.shape[0], timestep, slice(2, 3))[0]
    x.addcmul_(result, gate)
    del result, gate
    x.add_(block._apply_text_cross_attention(
        x, context, attn2, table, getattr(block, prompt_table_name, None),
        timestep, prompt_timestep, attention_mask, options))


def _av_feedforward(block, x, table, timestep, ff, normalize):
    shift, scale = block.get_ada_values(table, x.shape[0], timestep, slice(3, 5))
    norm = normalize(x, scale, shift)
    del shift, scale
    result = ff(norm)
    del norm
    gate = block.get_ada_values(table, x.shape[0], timestep, slice(5, 6))[0]
    x.addcmul_(result, gate)


def _av_cross(block, vx, ax, normalize_video, normalize_audio, v_pe, a_pe,
              v_timestep, a_timestep, v_gate, a_gate, options, run_a2v, run_v2a):
    video_table = block.scale_shift_table_a2v_ca_video
    audio_table = block.scale_shift_table_a2v_ca_audio
    if run_a2v:
        a_scale, a_shift = block.get_ada_values(audio_table[:4, :], ax.shape[0], a_timestep)[:2]
        v_scale, v_shift = block.get_ada_values(video_table[:4, :], vx.shape[0], v_timestep)[:2]
        video = normalize_video(vx, v_scale, v_shift)
        audio = normalize_audio(a_scale, a_shift)
        del a_scale, a_shift, v_scale, v_shift
        result = block.audio_to_video_attn(video, context=audio, pe=v_pe, k_pe=a_pe,
                                           transformer_options=options)
        del video, audio
        vx.addcmul_(result, block.get_ada_values(video_table[4:, :], vx.shape[0], v_gate)[0])
        del result
    if run_v2a:
        a_scale, a_shift = block.get_ada_values(audio_table[:4, :], ax.shape[0], a_timestep)[2:4]
        v_scale, v_shift = block.get_ada_values(video_table[:4, :], vx.shape[0], v_timestep)[2:4]
        audio = normalize_audio(a_scale, a_shift)
        video = normalize_video(vx, v_scale, v_shift)
        del a_scale, a_shift, v_scale, v_shift
        result = block.video_to_audio_attn(audio, context=video, pe=a_pe, k_pe=v_pe,
                                           transformer_options=options)
        del audio, video
        ax.addcmul_(result, block.get_ada_values(audio_table[4:, :], ax.shape[0], a_gate)[0])


def _av_forward(ops, ns, block, x, v_context, a_context, attention_mask, v_timestep, a_timestep,
                v_pe, a_pe, v_cross_pe, a_cross_pe, v_cross_scale_shift_timestep,
                a_cross_scale_shift_timestep, v_cross_gate_timestep, a_cross_gate_timestep,
                transformer_options, self_attention_mask, v_prompt_timestep, a_prompt_timestep):
    comfy = ns['comfy']
    vx, ax = x
    run_video = transformer_options.get('run_vx', True)
    run_audio = transformer_options.get('run_ax', True) and ax.numel() > 0
    audio_to_video = run_video and transformer_options.get('a2v_cross_attn', True) and ax.numel() > 0
    video_to_audio = run_audio and transformer_options.get('v2a_cross_attn', True)

    def video_norm(x, scale, shift):
        return _video_norm(comfy, x, scale, shift)

    def audio_norm(x, scale, shift):
        return ops.scale_shift(_rms(comfy, x), scale, shift)

    if run_video:
        _av_attention(block, vx, block.scale_shift_table, v_timestep, v_context, v_pe,
                      v_prompt_timestep, block.attn1, block.attn2,
                      'prompt_scale_shift_table', video_norm,
                      attention_mask, transformer_options, mask=self_attention_mask)
    if run_audio:
        _av_attention(block, ax, block.audio_scale_shift_table, a_timestep, a_context, a_pe,
                      a_prompt_timestep, block.audio_attn1, block.audio_attn2,
                      'audio_prompt_scale_shift_table', audio_norm,
                      attention_mask, transformer_options)
    if audio_to_video or video_to_audio:
        audio_base = _rms(comfy, ax)
        _av_cross(block, vx, ax, video_norm,
                  lambda scale, shift: ops.scale_shift(audio_base, scale, shift),
                  v_cross_pe, a_cross_pe, v_cross_scale_shift_timestep,
                  a_cross_scale_shift_timestep, v_cross_gate_timestep,
                  a_cross_gate_timestep, transformer_options, audio_to_video, video_to_audio)
        # The reference method keeps its audio normalization live through both cross paths.
    if run_video:
        _av_feedforward(block, vx, block.scale_shift_table, v_timestep, block.ff, video_norm)
    if run_audio:
        _av_feedforward(block, ax, block.audio_scale_shift_table, a_timestep, block.audio_ff, audio_norm)
    return vx, ax


def setup(model, root, device):
    module = type(root).__module__
    if module not in ('comfy.ldm.lightricks.model', 'comfy.ldm.lightricks.av_model'):
        return None, 'fusion=model unsupported'
    core = importlib.import_module(module)
    if module.endswith('.av_model') and type(root) is getattr(core, 'LTXAVModel', None):
        targets = specs(getattr(core, 'BasicAVTransformerBlock', None), 'forward', {_AV: _av_forward})
        return _setup_pointwise(model, root, device, 'LTX AV fusion', targets)
    if module.endswith('.model') and type(root) is getattr(core, 'LTXVModel', None):
        targets = specs(getattr(core, 'BasicTransformerBlock', None), 'forward',
                        {_VIDEO: _video_forward, _LEGACY: _legacy_forward})
        return _setup_pointwise(model, root, device, 'LTX video fusion', targets)
    return None, 'fusion=model unsupported'
