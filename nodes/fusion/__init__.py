# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import ast
import functools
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


def _source_matches(fn, expected, module):
    if (not inspect.isfunction(fn) or getattr(fn, "__wrapped__", None) is not None
            or fn.__module__ != module):
        return False
    try:
        return _source_tree(inspect.getsource(fn)) == expected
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
    if family is not None:
        try:
            adapter = importlib.import_module("." + family, __name__)
            return adapter.setup(model, root, device)
        except (ImportError, OSError) as error:
            log.info("[GPU Optimizer] %s API: %s", family, error)
            return None, f"fusion={family} API unavailable"
    if any(cls.__module__ == "comfy.ldm.minimax.model" for cls in type(root).__mro__):
        from .h3 import _h3_setup

        return _h3_setup(model, device)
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
}


@contextmanager
def _fusion_scope(fusion):
    token = _ACTIVE_FUSION.set(fusion)
    try:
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

    def _eligible(self, op, x, y, z):
        if op not in (0, 1, 2) or (op == 2) != (z is not None):
            return False
        tensors = (x, y) if z is None else (x, y, z)
        if (type(x) is not torch.Tensor or x.ndim not in (2, 3)
                or x.numel() < 16384 or x.numel() >= 2**31
                or x.shape[-1] % 8 or torch.is_grad_enabled() or kernels._compiling()
                or torch.is_autocast_enabled()):
            return False
        if x.device != self.device or x.dtype not in (torch.float16, torch.bfloat16):
            return False
        for t in tensors:
            if (type(t) is not torch.Tensor or t.device != x.device or t.dtype != x.dtype
                    or t.ndim != x.ndim or t.stride(-1) != 1 or t.shape[-1] != x.shape[-1]
                    or any(s < 0 for s in t.stride())
                    or sum((n - 1) * s for n, s in zip(t.shape, t.stride())) >= 2**31):
                return False
            if op < 2 and t.shape != x.shape:
                return False
            if op == 2 and (x.ndim != 3 or any(a not in (1, b) for a, b in zip(t.shape, x.shape))):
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

    def __call__(self, op, native, x, y, z=None):
        if not self._eligible(op, x, y, z):
            self.skipped += 1
            return native()
        tensors = (x, y) if z is None else (x, y, z)
        key = (op, x.dtype, tuple((tuple(t.shape), tuple(t.stride())) for t in tensors))
        if key in self.cache:
            if self.cache[key]:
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
            return native()
        # Do not keep full-sized probe buffers when VRAM is tight.
        size = x.numel() * x.element_size()
        if self.probes >= 8 or len(self.cache) >= 64:
            self.skipped += 1
            return native()
        if size > 128 * 1024**2:
            self.cache[key] = False
            self.skipped += 1
            return native()
        free, _ = torch.cuda.mem_get_info(self.device)
        if free < max(256 * 1024**2, 4 * size):
            self.skipped += 1
            return native()
        self.probes += 1
        self.cache[key] = False
        reference = native()
        try:
            candidate = self._launch(op, x, y, z)
            exact = (candidate.stride() == reference.stride()
                     and torch.equal(candidate, reference))
            del candidate
            if exact:
                base_times, fused_times = [], []
                for _ in range(2):
                    result, ms = self._timed(native)
                    del result
                    base_times.append(ms)
                    result, ms = self._timed(lambda: self._launch(op, x, y, z))
                    exact = torch.equal(result, reference)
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
        log.info("[GPU Optimizer] %s %s: %s", self.label, tuple(x.shape),
                 "exact and faster" if self.cache[key] else "native kernel retained")
        self.skipped += 1
        return reference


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
        if not isinstance(cls, type) or not _source_matches(original, _source_tree(source), cls.__module__):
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
