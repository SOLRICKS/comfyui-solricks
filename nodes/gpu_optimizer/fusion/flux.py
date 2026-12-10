# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import torch

from . import _gated_residual, _plain_silu, _setup_pointwise, _source_matches, _source_tree


_SILU = """
def forward(self, x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return self.gate_fn(x1).mul_(x2)
"""
_SILU_LEGACY = """
def forward(self, x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return self.gate_fn(x1) * x2
"""
_YAK = """
def forward(self, x: Tensor) -> Tensor:
    down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    return down_proj
"""
_SINGLE = """
def mlp_activation(self, mlp):
    if self.yak_mlp:
        return self.mlp_act(mlp[..., self.mlp_hidden_dim_first // 2:]) * mlp[..., :self.mlp_hidden_dim_first // 2]
    return self.mlp_act(mlp)
"""


def _silu(block, fusion, original, x):
    if not _plain_silu(block.gate_fn):
        return original(block, x)
    gate, value = x.chunk(2, dim=-1)
    return fusion(0, lambda: block.gate_fn(gate).mul_(value), gate, value)


def _silu_legacy(block, fusion, original, x):
    if not _plain_silu(block.gate_fn):
        return original(block, x)
    gate, value = x.chunk(2, dim=-1)
    return fusion(0, lambda: block.gate_fn(gate) * value, gate, value)


def _yak(block, fusion, original, x):
    if not _plain_silu(block.act_fn):
        return original(block, x)
    gate, value = block.gate_proj(x), block.up_proj(x)
    return block.down_proj(fusion(0, lambda: block.act_fn(gate) * value, gate, value))


def _single(block, fusion, original, mlp):
    if not block.yak_mlp or not _plain_silu(block.mlp_act):
        return original(block, mlp)
    half = block.mlp_hidden_dim_first // 2
    gate, value = mlp[..., half:], mlp[..., :half]
    return fusion(0, lambda: block.mlp_act(gate) * value, gate, value)


# Verified FLUX forward variants. Token-chunked execution stays native.
_APPLY_MOD = """
def apply_mod(tensor, m_mult, m_add=None, modulation_dims=None):
    if modulation_dims is None:
        if m_add is not None:
            return torch.addcmul(m_add, tensor, m_mult)
        else:
            return tensor * m_mult
    else:
        for d in modulation_dims:
            tensor[:, d[0]:d[1]] *= m_mult[:, d[2]:d[2] + 1]
            if m_add is not None:
                tensor[:, d[0]:d[1]] += m_add[:, d[2]:d[2] + 1]
        return tensor
"""
_DOUBLE_BLOCK = "sha256:1aa6e1edb8bc7138a58b4d55d9e2343b065e72f208dfcab6650bb60292003bba"
_SINGLE_BLOCK = "sha256:51ec8dd1b9da8b8ba7091e2cdeeca6c3ef666d4c2c9ecff231ab979a3eeb3931"


# Normalized forward fingerprints; no upstream forward is compiled or executed here.
_DOUBLE_CHUNKED = "sha256:02cf4d678ec7856f71e71bd41247d0585722eabe0b9572c35f4cb4ca6a78b146"
_SINGLE_CHUNKED = "sha256:d8f5de5cbe413f5ad42b9dd80be3f13c562f6c1a2504b31f99d8898e9efb4f21"
_SINGLE_HELPER = "sha256:90fda4ba20bc7978cfd8b165534ae199d8707026a1874f34a0c414bf59aaecce"


def _split_qkv(packed, heads, norm):
    q, k, v = packed.view(*packed.shape[:2], 3, heads, -1).permute(2, 0, 3, 1, 4)
    q, k = norm(q, k, v)
    return q, k, v


def _project(x, mod, norm, attn, normalize, heads):
    return _split_qkv(attn.qkv(normalize(x, norm, mod.scale, mod.shift, None)), heads, attn.norm)


def _attend(block, original, qkv, pe, mask, options, patches, extra):
    q, k, v = qkv
    for patch in patches.get("attn1_patch", ()):
        changed = patch(q, k, v, pe=pe, attn_mask=mask, extra_options=extra)
        q, k, v = (changed.get("q", q), changed.get("k", k), changed.get("v", v))
        pe, mask = changed.get("pe", pe), changed.get("attn_mask", mask)
    wrap = original.__globals__["AttentionTensorContainer"]
    result = original.__globals__["attention"](
        wrap(q), wrap(k), wrap(v), pe=pe, mask=mask, transformer_options=options,
        preferred_attention=block.comfy_attention)
    return result


def _output_patches(result, patches, extra):
    for patch in patches.get("attn1_output_patch", ()):
        result = patch(result, extra)
    return result


def _double_block(block, fusion, original, img, txt, vec, pe, attn_mask=None,
                  modulation_dims_img=None, modulation_dims_txt=None, transformer_options={}):
    image_mod, text_mod = (block.img_mod(vec), block.txt_mod(vec)) if block.modulation else vec
    patches = transformer_options.get("patches", {})
    extra = transformer_options.copy()
    normalize = original.__globals__["modulated_norm"]
    iq, ik, iv = _project(img, image_mod[0], block.img_norm1, block.img_attn, normalize, block.num_heads)
    tq, tk, tv = _project(txt, text_mod[0], block.txt_norm1, block.txt_attn, normalize, block.num_heads)
    q = torch.cat((tq, iq), dim=2)
    del tq, iq
    k = torch.cat((tk, ik), dim=2)
    del tk, ik
    v = torch.cat((tv, iv), dim=2)
    del tv, iv
    extra["img_slice"] = [txt.shape[1], q.shape[2]]
    attn = _attend(block, original, (q, k, v), pe, attn_mask, transformer_options, patches, extra)
    del q, k, v
    attn = _output_patches(attn, patches, extra)
    text_out, image_out = attn[:, :txt.shape[1]], attn[:, txt.shape[1]:]
    _gated_residual(fusion, img, block.img_attn.proj(image_out), image_mod[0].gate, inplace=True)
    del image_out
    mod = image_mod[1]
    _gated_residual(fusion, img, block.img_mlp(normalize(img, block.img_norm2, mod.scale, mod.shift, None)),
                    mod.gate, inplace=True)
    _gated_residual(fusion, txt, block.txt_attn.proj(text_out), text_mod[0].gate, inplace=True)
    del text_out
    mod = text_mod[1]
    _gated_residual(fusion, txt, block.txt_mlp(normalize(txt, block.txt_norm2, mod.scale, mod.shift, None)),
                    mod.gate, inplace=True)
    if txt.dtype == torch.float16:
        txt = torch.nan_to_num(txt, nan=0.0, posinf=65504, neginf=-65504)
    return img, txt


def _single_block(block, fusion, original, x, vec, pe, attn_mask=None,
                  modulation_dims=None, transformer_options={}, *, helper=False):
    mod = block.modulation(vec)[0] if block.modulation else vec
    patches = transformer_options.get("patches", {})
    extra = transformer_options.copy()
    normed = original.__globals__["modulated_norm"](x, block.pre_norm, mod.scale, mod.shift, None)
    packed, mlp = block.linear1(normed).split((3 * block.hidden_size, block.mlp_hidden_dim_first), dim=-1)
    del normed
    qkv = _split_qkv(packed, block.num_heads, block.norm)
    del packed
    attn = _attend(block, original, qkv, pe, attn_mask, transformer_options, patches, extra)
    del qkv
    attn = _output_patches(attn, patches, extra)
    if helper:
        mlp = block.mlp_activation(mlp)
    elif block.yak_mlp:
        half = block.mlp_hidden_dim_first // 2
        mlp = block.mlp_act(mlp[..., half:]) * mlp[..., :half]
    else:
        mlp = block.mlp_act(mlp)
    _gated_residual(fusion, x, block.linear2(torch.cat((attn, mlp), 2)), mod.gate, inplace=True)
    return torch.nan_to_num(x, nan=0.0, posinf=65504, neginf=-65504) if x.dtype == torch.float16 else x


def _residual_specs(layers):
    native = getattr(layers, "apply_mod", None)
    if not _source_matches(native, _source_tree(_APPLY_MOD), layers.__name__):
        return []

    def double(block, fusion, original, img, txt, vec, pe, attn_mask=None,
               modulation_dims_img=None, modulation_dims_txt=None, transformer_options={}):
        if (modulation_dims_img is not None or modulation_dims_txt is not None
                or transformer_options.get("chunk_tokens")
                or original.__globals__.get("apply_mod") is not native):
            return original(block, img, txt, vec, pe, attn_mask, modulation_dims_img,
                            modulation_dims_txt, transformer_options)
        return _double_block(block, fusion, original, img, txt, vec, pe, attn_mask,
                             modulation_dims_img, modulation_dims_txt, transformer_options)

    def single_adapter(helper):
        def single(block, fusion, original, x, vec, pe, attn_mask=None,
                   modulation_dims=None, transformer_options={}):
            if (modulation_dims is not None or transformer_options.get("chunk_tokens")
                    or original.__globals__.get("apply_mod") is not native):
                return original(block, x, vec, pe, attn_mask, modulation_dims, transformer_options)
            return _single_block(block, fusion, original, x, vec, pe, attn_mask,
                                 modulation_dims, transformer_options, helper=helper)
        return single

    double_type = getattr(layers, "DoubleStreamBlock", None)
    single_type = getattr(layers, "SingleStreamBlock", None)
    return [
        (double_type, "forward", _DOUBLE_BLOCK, double),
        (double_type, "forward", _DOUBLE_CHUNKED, double),
        (single_type, "forward", _SINGLE_BLOCK, single_adapter(False)),
        (single_type, "forward", _SINGLE_HELPER, single_adapter(True)),
        (single_type, "forward", _SINGLE_CHUNKED, single_adapter(True)),
    ]


def setup(model, root, device):
    if type(root).__module__ == "comfy.ldm.flux3.model":
        return None, "fusion=FLUX 3 native kernels retained"
    from comfy.ldm.flux import layers, model as core

    if type(root) is not getattr(core, "Flux", None):
        return None, "fusion=model unsupported"
    return _setup_pointwise(model, root, device, "FLUX fusion", [
        (getattr(layers, "SiLUActivation", None), "forward", _SILU, _silu,
         lambda block: _plain_silu(getattr(block, "gate_fn", None))),
        (getattr(layers, "SiLUActivation", None), "forward", _SILU_LEGACY, _silu_legacy,
         lambda block: _plain_silu(getattr(block, "gate_fn", None))),
        (getattr(layers, "YakMLP", None), "forward", _YAK, _yak,
         lambda block: _plain_silu(getattr(block, "act_fn", None))),
        (getattr(layers, "SingleStreamBlock", None), "mlp_activation", _SINGLE, _single,
         lambda block: getattr(block, "yak_mlp", False) and _plain_silu(getattr(block, "mlp_act", None))),
    ] + _residual_specs(layers))
