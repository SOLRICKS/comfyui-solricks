# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

"""Model-specific exact fusion adapters and shared patch utilities."""

import ast
import functools
import hashlib
import importlib
import inspect
import logging
import math
import textwrap
import types
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch

from . import kernels


_FUSION_MARK = "_solricks_h3_fusion"


def _transformer(model: Any, *, create: bool = True) -> dict[str, Any]:
    """Use create=False when inspecting a patcher that must remain unchanged."""
    if create:
        return model.model_options.setdefault("transformer_options", {})
    return model.model_options.get("transformer_options", {})


def _source_tree(source):
    tree = ast.parse(textwrap.dedent(source))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and ast.get_docstring(node) is not None:
            node.body.pop(0)
    return ast.dump(tree, include_attributes=False)


def _source_digest(source):
    tree = ast.parse(textwrap.dedent(source))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and ast.get_docstring(node) is not None:
            node.body.pop(0)

    def canonical(node):
        if isinstance(node, ast.AST):
            return (type(node).__name__, tuple((name, canonical(value))
                    for name, value in ast.iter_fields(node) if name != "type_params" or value))
        if isinstance(node, list):
            return tuple(canonical(value) for value in node)
        return node

    return "sha256:" + hashlib.sha256(repr(canonical(tree)).encode()).hexdigest()


def _source_reference(source):
    return source if source.startswith("sha256:") else _source_tree(source)


def _source_matches(fn, expected, module):
    if (not inspect.isfunction(fn) or getattr(fn, "__wrapped__", None) is not None
            or fn.__module__ != module):
        return False
    try:
        source = inspect.getsource(fn)
        return (_source_digest(source) if expected.startswith("sha256:") else _source_tree(source)) == expected
    except (OSError, TypeError, SyntaxError):
        return False


def _owned_fusion(value):
    return getattr(getattr(value, "__func__", None), _FUSION_MARK, False) is True


def _fusion_setup(model, device):
    try:
        root = model.get_model_object("diffusion_model")
    except (AttributeError, KeyError, TypeError):
        root = None
    family = _FAMILIES.get(type(root).__module__)
    try:
        if family is not None:
            adapter = importlib.import_module("." + family, __name__)
            return adapter.setup(model, root, device)
        if any(cls.__module__ == "comfy.ldm.minimax.model" for cls in type(root).__mro__):
            from .h3 import _h3_setup

            return _h3_setup(model, device)
    except Exception as error:
        if kernels._fatal_cuda_error(error):
            raise
        # Model-specific fusion is optional; API drift must leave the native model intact.
        label = family or "H3"
        log.info("[GPU Optimizer] %s fusion setup unavailable: %s: %s", label, type(error).__name__, error)
        return None, f"fusion={label} API unavailable"
    return None, "fusion=model unsupported"


log = logging.getLogger("GPUOptimizer")
_ACTIVE_FUSION = ContextVar("solricks_active_fusion", default=None)
_FAMILIES = {
    "comfy.ldm.flux.model": "flux",
    "comfy.ldm.flux3.model": "flux",
    "comfy.ldm.krea2.model": "krea",
    "comfy.ldm.lumina.model": "zimage",
    "comfy.ldm.qwen_image.model": "qwen",
    "comfy.ldm.qwen_image21.model": "qwen",
    "comfy.ldm.ideogram4.model": "ideogram",
    "comfy.ldm.modules.diffusionmodules.openaimodel": "unet",
    "comfy.ldm.wan.model": "wan",
    "comfy.ldm.lightricks.model": "ltx",
    "comfy.ldm.lightricks.av_model": "ltx",
    "comfy.ldm.hunyuan_video.model": "hunyuan",
    "comfy.ldm.modules.diffusionmodules.mmdit": "sd3",
    "comfy.ldm.cosmos.predict2": "cosmos",
}


@contextmanager
def _fusion_scope(fusion):
    token = _ACTIVE_FUSION.set(fusion)
    try:
        disk_cache = getattr(fusion, "disk_cache", None)
        if disk_cache is not None:
            disk_cache.begin_session()
        yield
    finally:
        _ACTIVE_FUSION.reset(token)


def _has_forward_hooks(block):
    module = torch.nn.modules.module
    return (bool(module._global_forward_hooks or module._global_forward_pre_hooks)
            or any(m._forward_hooks or m._forward_pre_hooks for m in block.modules()))


def _plain_silu(layer):
    return (type(layer) is torch.nn.SiLU and not layer.inplace
            and getattr(layer.forward, "__func__", None) is torch.nn.SiLU.forward
            and not layer._forward_hooks and not layer._forward_pre_hooks
            and not torch.nn.modules.module._global_forward_hooks
            and not torch.nn.modules.module._global_forward_pre_hooks)


def _pointwise_equal(op, candidate, reference):
    if (candidate.shape != reference.shape or candidate.dtype != reference.dtype
            or candidate.device != reference.device or candidate.stride() != reference.stride()):
        return False
    if op < 3:
        return torch.equal(candidate, reference)
    # Compare the representation, including signed zeros and subnormal values.
    if candidate.stride(-1) != 1:
        return False
    bits = torch.int32 if candidate.dtype == torch.float32 else torch.int16
    return torch.equal(candidate.view(bits), reference.view(bits))


def _broadcast_operand(x, value):
    return value.unsqueeze(0) if type(x) is torch.Tensor and type(value) is torch.Tensor and x.ndim == 3 and value.ndim == 2 else value


def _gated_residual(fusion, x, gate, hidden, *, inplace=False):
    gate, hidden = _broadcast_operand(x, gate), _broadcast_operand(x, hidden)
    native = lambda: x + gate * hidden
    if inplace:
        return fusion(3, native, x, gate, hidden, inplace=True)
    return fusion(3, native, x, gate, hidden)


def _scale_shift(fusion, x, scale, shift):
    scale, shift = _broadcast_operand(x, scale), _broadcast_operand(x, shift)
    return fusion(4, lambda: (1 + scale) * x + shift, x, scale, shift)


def _scale(fusion, x, scale):
    scale = _broadcast_operand(x, scale)
    return fusion(5, lambda: x * (1 + scale), x, scale)


class _PointwiseFusion:
    def __init__(self, label, device, kernel):
        self.label = label
        self.device = device
        self.kernel = kernel
        self.cache = {}
        self.calls = self.elements = self.skipped = 0
        self.indexed_calls = self.inference_row_checks = 0
        self.probes = 0

    def snapshot(self):
        return self.calls, self.elements, self.skipped

    def stats_snapshot(self) -> tuple[int, int, int]:
        return self.snapshot()

    def log_stats(self, before: tuple[int, int, int]) -> str:
        calls, elements, skipped = (a - b for a, b in zip(self.snapshot(), before))
        log.debug("[GPU Optimizer] %s: %d fused calls, %.1fM elements, %d native calls",
                  self.label, calls, elements / 1e6, skipped)
        return f"{self.label}: {calls} fused, {skipped} native"

    def _eligible(self, op, x, y, z):
        if op not in (0, 1, 2, 3, 4, 5, 6) or (op in (2, 3, 4, 6)) != (z is not None):
            return False
        tensors = (x, y) if z is None else (x, y, z)
        if (type(x) is not torch.Tensor or x.ndim not in (2, 3)
                or x.numel() < 16384 or x.numel() >= 2**31
                or x.shape[-1] % 8 or torch.is_grad_enabled() or kernels._compiling()
                or torch.is_autocast_enabled()):
            return False
        dtypes = (torch.float16, torch.bfloat16, torch.float32) if op >= 3 else (torch.float16, torch.bfloat16)
        if x.device != self.device or x.dtype not in dtypes:
            return False
        for t in tensors:
            if (type(t) is not torch.Tensor or t.device != x.device or t.dtype != x.dtype
                    or t.ndim != x.ndim or t.stride(-1) != 1 or t.shape[-1] != x.shape[-1]
                    or any(s < 0 for s in t.stride())
                    or sum((n - 1) * s for n, s in zip(t.shape, t.stride())) >= 2**31):
                return False
            if op < 2 and t.shape != x.shape:
                return False
            if op == 2 and x.ndim != 3:
                return False
            if op >= 2 and any(a not in (1, b) for a, b in zip(t.shape, x.shape)):
                return False
        return not kernels._capturing(self.device)

    def _launch(self, op, x, y, z):
        return kernels._pointwise_launch(self.kernel, op, x, y, z)

    def _timed(self, fn):
        with torch.cuda.device(self.device):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            out = fn()
            end.record()
            end.synchronize()
            return out, start.elapsed_time(end)

    def __call__(self, op, native, x, y, z=None, *, inplace=False):
        def fallback():
            return x.add_(y * z) if inplace else native()

        if (not self._eligible(op, x, y, z)
                or (inplace and (op != 3 or not x.is_contiguous()
                    or not x.is_inference() or not torch.is_inference_mode_enabled()
                    or any(t.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
                           for t in (y, z))))):
            self.skipped += 1
            return fallback()
        tensors = (x, y) if z is None else (x, y, z)
        key = (op, x.dtype, tuple((tuple(t.shape), tuple(t.stride())) for t in tensors), inplace)
        if key in self.cache:
            if self.cache[key]:
                if inplace:
                    # Do not replay an in-place operation after a failed launch.
                    kernels._pointwise_launch(self.kernel, op, x, y, z, out=x)
                    self.calls += 1
                    self.elements += x.numel()
                    return x
                try:
                    out = self._launch(op, x, y, z)
                except Exception as error:
                    if not kernels._triton_probe_error(error):
                        raise
                    self.cache[key] = False
                    log.info("[GPU Optimizer] %s fusion fallback: %s", self.label, error)
                else:
                    self.calls += 1
                    self.elements += x.numel()
                    return out
            self.skipped += 1
            return fallback()
        # Do not keep full-sized probe buffers when VRAM is tight.
        size = x.numel() * x.element_size()
        if self.probes >= 8 or len(self.cache) >= 64:
            self.skipped += 1
            return fallback()
        if size > 128 * 1024**2:
            self.cache[key] = False
            self.skipped += 1
            return fallback()
        free, _ = torch.cuda.mem_get_info(self.device)
        if free < max(256 * 1024**2, (5 if inplace else 4) * size):
            self.skipped += 1
            return fallback()
        self.probes += 1
        self.cache[key] = False
        reference = native()

        def candidate_call(work=None):
            if inplace:
                return kernels._pointwise_launch(self.kernel, op, work, y, z, out=work)
            return self._launch(op, x, y, z)

        try:
            candidate = candidate_call(x.clone() if inplace else None)
            exact = _pointwise_equal(op, candidate, reference)
            del candidate
            if exact:
                base_times, fused_times = [], []
                for _ in range(2):
                    if inplace:
                        work = x.clone()
                        result, ms = self._timed(lambda: work.add_(y * z))
                        del work
                    else:
                        result, ms = self._timed(native)
                    del result
                    base_times.append(ms)
                    work = x.clone() if inplace else None
                    result, ms = self._timed(lambda: candidate_call(work))
                    exact = _pointwise_equal(op, result, reference)
                    del work
                    del result
                    if not exact:
                        break
                    fused_times.append(ms)
                self.cache[key] = (exact and len(fused_times) == 2
                                   and all(math.isfinite(ms) and ms > 0 for ms in base_times + fused_times)
                                   and max(fused_times) < min(base_times) * 0.90)
        except Exception as error:
            if not kernels._triton_probe_error(error):
                raise
            log.info("[GPU Optimizer] %s fusion probe: %s", self.label, error)
        log.debug("[GPU Optimizer] %s %s: %s", self.label, tuple(x.shape),
                 "exact and faster" if self.cache[key] else "native kernel retained")
        self.skipped += 1
        return x.copy_(reference) if inplace else reference


def _setup_pointwise(model, root, device, label, specs):
    patches = getattr(model, "object_patches", None)
    add = getattr(model, "add_object_patch", None)
    if not isinstance(patches, dict) or not callable(add):
        return None, "fusion=object patch API unavailable"
    if not kernels._installed("triton"):
        return None, "fusion=Triton unavailable"
    checked = []
    for cls, method, source, optimized, *conditions in specs:
        original = getattr(cls, method, None)
        if not isinstance(cls, type) or not _source_matches(original, _source_reference(source), cls.__module__):
            continue
        namespace = original.__globals__
        if ("F" in original.__code__.co_names and namespace.get("F") is not torch.nn.functional
                or "torch" in original.__code__.co_names and namespace.get("torch") is not torch):
            continue
        checked.append((cls, method, original, optimized, conditions[0] if conditions else None))
    if not checked:
        return None, f"fusion={label} source changed"
    targets = []
    for path, block in root.named_modules():
        if not path:
            continue
        for cls, method, original, optimized, accept in checked:
            if type(block) is not cls or (accept is not None and not accept(block)):
                continue
            prefix = "diffusion_model." + path
            name = prefix + "." + method
            if any(p == prefix or p.startswith(prefix + ".") or prefix.startswith(p + ".") for p in patches):
                continue
            try:
                current = model.get_model_object(name)
            except (AttributeError, KeyError, TypeError):
                continue
            if getattr(current, "__func__", None) is original and getattr(current, "__self__", None) is block:
                targets.append((name, block, original, optimized))
    if not targets:
        return None, f"fusion=no unmodified {label} targets"
    try:
        kernel = kernels._load_pointwise_kernel()
    except Exception as error:
        if not kernels._triton_probe_error(error):
            raise
        log.info("[GPU Optimizer] Triton: %s", error)
        return None, "fusion=Triton unavailable"
    fusion = _PointwiseFusion(label, device, kernel)

    def wrap(original, optimized):
        @functools.wraps(original)
        def forward(block, *args, **kwargs):
            if (_ACTIVE_FUSION.get() is not fusion or torch.is_grad_enabled()
                    or _has_forward_hooks(block)
                    or kernels._compiling() or torch.is_autocast_enabled()):
                return original(block, *args, **kwargs)
            return optimized(block, fusion, original, *args, **kwargs)
        setattr(forward, _FUSION_MARK, True)
        return forward

    installed = []
    try:
        for name, block, original, optimized in targets:
            installed.append(name)
            add(name, types.MethodType(wrap(original, optimized), block))
    except BaseException:
        for name in installed:
            if _owned_fusion(patches.get(name)):
                patches.pop(name)
        raise
    return fusion, f"fusion={label} ({len(targets)} targets; runtime probe pending)"
