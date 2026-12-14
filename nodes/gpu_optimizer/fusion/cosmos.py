# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

"""NVIDIA Cosmos Predict2 modulation on packed video views."""

from . import _setup_pointwise
from ._verified import specs

_BLOCK = '17b169e1ddebb74493472fbb99de21699e0d82b845a5b856b37710bc628a4a76'
def _block_forward(ops, ns, block, x_B_T_H_W_D, emb_B_T_D, crossattn_emb,
                   rope_emb_L_1_1_D, adaln_lora_B_T_3D, extra_per_block_pos_emb,
                   transformer_options):
    x = x_B_T_H_W_D
    residual_dtype, compute_dtype = x.dtype, emb_B_T_D.dtype
    if extra_per_block_pos_emb is not None:
        x = x + extra_per_block_pos_emb
    del x_B_T_H_W_D
    rearrange = ns['rearrange']
    addcmul = ns['torch'].addcmul

    def modulation(layer):
        values = layer(emb_B_T_D)
        if block.use_adaln_lora:
            values = values + adaln_lora_B_T_3D
        return values.chunk(3, dim=-1)

    triples = [modulation(layer) for layer in (
        block.adaln_modulation_self_attn, block.adaln_modulation_cross_attn,
        block.adaln_modulation_mlp)]
    triples = [tuple(rearrange(t, 'b t d -> b t 1 1 d') for t in group) for group in triples]
    _, frames, height, width, _ = x.shape

    def normalize(value, norm, triple):
        shift, scale, _ = triple
        return ops.cosmos_mod(norm(value), scale, shift).to(compute_dtype)

    def attend(value, norm, attention, context, triple):
        z = normalize(value, norm, triple)
        z = rearrange(z, 'b t h w d -> b (t h w) d')
        result = attention(z, context, rope_emb=rope_emb_L_1_1_D,
                           transformer_options=transformer_options)
        result = rearrange(result, 'b (t h w) d -> b t h w d', t=frames, h=height, w=width)
        return addcmul(value, triple[2].to(residual_dtype), result.to(residual_dtype))

    x = attend(x, block.layer_norm_self_attn, block.self_attn, None, triples[0])
    x = attend(x, block.layer_norm_cross_attn, block.cross_attn, crossattn_emb, triples[1])
    norm = normalize(x, block.layer_norm_mlp, triples[2])
    patches = transformer_options.get('patches', {})
    if 'mlp_patch' in patches:
        args = {'x': norm, 'transformer_options': transformer_options}
        for patch in patches['mlp_patch']:
            args = patch(args)
        norm = args['x']
    result = block.mlp(norm)
    return addcmul(x, triples[2][2].to(residual_dtype), result.to(residual_dtype))


def setup(model, root, device):
    from comfy.ldm.cosmos import predict2 as core

    if type(root) is not getattr(core, 'MiniTrainDIT', None):
        return None, 'fusion=model unsupported'
    targets = specs(getattr(core, 'Block', None), 'forward', {_BLOCK: _block_forward})
    return _setup_pointwise(model, root, device, 'Cosmos Predict2 fusion', targets)
