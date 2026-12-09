# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

from . import _plain_silu, _setup_pointwise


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


def setup(model, root, device):
    if type(root).__module__ == "comfy.ldm.flux3.model":
        return None, "fusion=FLUX 3 native kernels retained"
    from comfy.ldm.flux import layers, model as core

    if type(root) is not getattr(core, "Flux", None):
        return None, "fusion=model unsupported"
    return _setup_pointwise(model, root, device, "FLUX SwiGLU", [
        (getattr(layers, "SiLUActivation", None), "forward", _SILU, _silu,
         lambda block: _plain_silu(getattr(block, "gate_fn", None))),
        (getattr(layers, "SiLUActivation", None), "forward", _SILU_LEGACY, _silu_legacy,
         lambda block: _plain_silu(getattr(block, "gate_fn", None))),
        (getattr(layers, "YakMLP", None), "forward", _YAK, _yak,
         lambda block: _plain_silu(getattr(block, "act_fn", None))),
        (getattr(layers, "SingleStreamBlock", None), "mlp_activation", _SINGLE, _single,
         lambda block: getattr(block, "yak_mlp", False) and _plain_silu(getattr(block, "mlp_act", None))),
    ])
