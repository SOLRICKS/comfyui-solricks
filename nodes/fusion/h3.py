# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import functools
import logging
import types
import uuid
import weakref

import torch

from . import _FUSION_MARK, _source_matches, _source_tree, _transformer
from .kernels import (
    _capturing, _compiling, _fatal_cuda_error, _installed,
    _load_modulation_kernel, _triton_probe_error,
)


log = logging.getLogger("GPUOptimizer")
_FUSION_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MIN_FUSION_ELEMENTS = 16384


class _H3Fusion:
    def __init__(self, native, kernel, device):
        self.native = native
        self.kernel = kernel
        self.device = device
        self.verified = {}
        self.row_cache = {}
        self.calls = self.elements = self.skipped = 0
        self.indexed_calls = self.inference_row_checks = 0

    def snapshot(self):
        return self.calls, self.elements, self.skipped

    def _valid_rows(self, row, n, table_rows):
        if type(row) is int:
            return -table_rows <= row < table_rows
        if (not isinstance(row, torch.Tensor) or row.dtype != torch.long
                or row.device != self.device or row.ndim != 1
                or row.numel() != n or not row.is_contiguous()):
            return False
        # Inference tensors lack a version counter, so check the indices again.
        if row.is_inference():
            self.inference_row_checks += 1
            lo, hi = torch.aminmax(row)
            return int(lo.item()) >= -table_rows and int(hi.item()) < table_rows
        key = (id(row), row._version, table_rows)
        previous = self.row_cache.get(key)
        if previous is not None and previous[0]() is row:
            return previous[1]
        lo, hi = torch.aminmax(row)
        valid = int(lo.item()) >= -table_rows and int(hi.item()) < table_rows
        if len(self.row_cache) >= 32:
            self.row_cache.clear()
        self.row_cache[key] = (weakref.ref(row), valid)
        return valid

    def _eligible(self, h, shift, scale):
        return (h.ndim == 2 and h.is_contiguous() and h.device == self.device
                and h.dtype in (torch.float16, torch.bfloat16)
                and 0 < h.shape[1] <= 16384 and h.shape[1] % 8 == 0
                and all(t.ndim == 2 and t.device == h.device and t.dtype in _FUSION_DTYPES
                        and t.shape[1] == h.shape[1] and t.stride(1) == 1
                        and t.stride(0) >= t.shape[1] for t in (shift, scale))
                and shift.shape == scale.shape and 0 < shift.shape[0] < 2**20
                and max(shift.stride(0), scale.stride(0)) * shift.shape[0] < 2**31
                and not torch.is_grad_enabled() and not _compiling()
                and not _capturing(self.device))

    def _launch(self, h, shift, scale, row):
        indexed = isinstance(row, torch.Tensor)
        scalar = 0 if indexed else row % scale.shape[0]
        tile = 512
        with torch.cuda.device(self.device):
            self.kernel[((h.numel() + tile - 1) // tile,)](
                h, shift, scale, row if indexed else h, h.numel(), scalar, scale.shape[0],
                h.shape[1], shift.stride(0), scale.stride(0), indexed, tile,
                num_warps=4, enable_fp_fusion=False)

    def _verify(self, h, shift, scale, row):
        key = (h.dtype, shift.dtype, scale.dtype, h.shape[1], shift.stride(0),
               scale.stride(0), isinstance(row, torch.Tensor))
        if key in self.verified:
            return self.verified[key]
        count = min(16, h.shape[0])
        ids = row[:count] if isinstance(row, torch.Tensor) else row
        try:
            probe = h[:count].clone()
            ref = probe.clone()
            self.native(ref, shift, scale, [(0, count, ids)])
        except torch.cuda.OutOfMemoryError as error:
            if _fatal_cuda_error(error):
                raise
            self.verified[key] = False
            log.info("[GPU Optimizer] H3 modulation probe ran out of VRAM")
            return False
        try:
            self._launch(probe, shift, scale, ids)
            valid = bool(torch.equal(probe, ref))
        except Exception as error:
            if not _triton_probe_error(error):
                raise
            log.warning("[GPU Optimizer] H3 fusion probe: %s", error)
            valid = False
        self.verified[key] = valid
        log.info("[GPU Optimizer] H3 modulation %s: %s", h.dtype,
                 "exact probe passed" if valid else "native kernel retained")
        return valid

    def __call__(self, h, shift, scale, segments):
        if not self._eligible(h, shift, scale):
            self.skipped += len(segments)
            return self.native(h, shift, scale, segments)
        # Check that the segments cover the entire packed stream.
        end = 0
        for a, b, row in segments:
            if type(a) is not int or type(b) is not int or a != end or not a <= b <= h.shape[0]:
                self.skipped += len(segments)
                return self.native(h, shift, scale, segments)
            end = b
        if end != h.shape[0]:
            self.skipped += len(segments)
            return self.native(h, shift, scale, segments)
        for a, b, row in segments:
            part = h[a:b]
            if (part.numel() < _MIN_FUSION_ELEMENTS or part.numel() >= 2**31
                    or not self._valid_rows(row, b - a, scale.shape[0])
                    or not self._verify(part, shift, scale, row)):
                self.native(h, shift, scale, [(a, b, row)])
                self.skipped += 1
                continue
            # A failed launch may have already modified part of h.
            self._launch(part, shift, scale, row)
            self.calls += 1
            self.indexed_calls += isinstance(row, torch.Tensor)
            self.elements += part.numel()
        return h


# ComfyUI H3 adapter reference functions.
_H3_SOURCE = {name: _source_tree(source) for name, source in {
    "forward": """
        def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
            attention = self.attn if attention is None else attention
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
            h = _mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
            x = _mod_gate(x, gate_msa, attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options), mod_segments)
            h = _mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
            return _mod_gate(x, gate_mlp, self.mlp(h), mod_segments)
    """,
    "_mod_scale_shift": """
        def _mod_scale_shift(h, shift, scale, segments):
            for a, b, row in segments:
                h[a:b].mul_(1.0 + _mod_row(scale, row, h.dtype)).add_(_mod_row(shift, row, h.dtype))
            return h
    """,
    "_mod_row": """
        def _mod_row(vecs, row, dtype):
            return vecs[row].to(dtype)
    """,
}.items()}


def _h3_source_matches(fn, name, module):
    return _source_matches(fn, _H3_SOURCE[name], module)


def _h3_setup(model, device):
    patches = getattr(model, "object_patches", None)
    add = getattr(model, "add_object_patch", None)
    if not isinstance(patches, dict) or not callable(add):
        return None, "fusion=object patch API unavailable"
    if not _installed("triton"):
        return None, "fusion=Triton unavailable"
    try:
        from comfy.ldm.minimax import model as core
    except (ImportError, AttributeError):
        return None, "fusion=H3 API unavailable"
    try:
        root = model.get_model_object("diffusion_model")
    except (AttributeError, KeyError, TypeError):
        return None, "fusion=model unsupported"
    model_type = getattr(core, "MiniMaxH3Model", None)
    block_type = getattr(core, "DiTBlock", None)
    native = getattr(core, "_mod_scale_shift", None)
    if (not isinstance(model_type, type) or not isinstance(root, model_type)
            or not isinstance(block_type, type) or not callable(native)):
        return None, "fusion=model unsupported"
    original = block_type.forward
    gate = getattr(core, "_mod_gate", None)
    if (not callable(gate)
            or not _h3_source_matches(original, "forward", core.__name__)
            or not _h3_source_matches(native, "_mod_scale_shift", core.__name__)
            or not _h3_source_matches(getattr(core, "_mod_row", None), "_mod_row", core.__name__)):
        return None, "fusion=H3 forward changed"
    targets = []
    for i, block in enumerate(getattr(root, "blocks", ())):
        name = f"diffusion_model.blocks.{i}.forward"
        if type(block) is not block_type or name in patches:
            continue
        try:
            current = model.get_model_object(name)
        except (AttributeError, KeyError, TypeError):
            continue
        if getattr(current, "__func__", None) is original and getattr(current, "__self__", None) is block:
            targets.append((name, block))
    if not targets:
        return None, "fusion=no unmodified H3 blocks"
    try:
        kernel = _load_modulation_kernel()
    except Exception as error:
        if not _triton_probe_error(error):
            raise
        log.info("[GPU Optimizer] Triton: %s", error)
        return None, "fusion=Triton unavailable"
    fusion = _H3Fusion(native, kernel, device)
    owner = uuid.uuid4().hex

    @functools.wraps(original)
    def forward(block, *args, **kwargs):
        options = kwargs.get("transformer_options", args[4] if len(args) > 4 else None)
        if not isinstance(options, dict) or options.get(_FUSION_MARK) != owner:
            return original(block, *args, **kwargs)
        return fused_block(block, *args, **kwargs)

    def fused_block(block, x, t_emb, mod_segments, rope_freqs, transformer_options, attention=None):
        attention = block.attn if attention is None else attention
        shift1, scale1, gate1, shift2, scale2, gate2 = block.adaln_proj(t_emb)
        h = fusion(block.norm1(x), shift1, scale1, mod_segments)
        x = gate(x, gate1, attention(h, rope_freqs=rope_freqs,
                                    transformer_options=transformer_options), mod_segments)
        h = fusion(block.norm2(x), shift2, scale2, mod_segments)
        return gate(x, gate2, block.mlp(h), mod_segments)

    setattr(forward, _FUSION_MARK, True)
    for name, block in targets:
        add(name, types.MethodType(forward, block))
    _transformer(model)[_FUSION_MARK] = owner
    return fusion, f"fusion=H3 modulation ({len(targets)} blocks)"
