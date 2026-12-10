# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

"""Pressure-aware admission for ComfyUI's existing dynamic weight prefetch queue."""

import inspect
import logging
from contextlib import contextmanager
from contextvars import ContextVar

import torch

if __package__:
    from .fusion.kernels import _capturing, _compiling, _fatal_cuda_error
else:
    from fusion.kernels import _capturing, _compiling, _fatal_cuda_error

log = logging.getLogger("GPUOptimizer")
KEY = "solricks.gpu_optimizer.memory"
KIND = "diffusion_model"
_ACTIVE = ContextVar("solricks_memory_policy", default=None)
_MIB = 1024**2
# Hysteresis avoids repeatedly enabling and disabling prefetch near the limit.
_LOW = 512 * _MIB
_HIGH = 1024 * _MIB


class MemoryPolicy:
    def __init__(self, device, root=None):
        self.device = device
        self.root = root

    def __deepcopy__(self, memo):
        memo[id(self)] = self
        return self

    def pressure(self, previous):
        driver_free, _ = torch.cuda.mem_get_info(self.device)
        # Use the driver's free bytes plus unused torch allocator space only.
        # Do not include reclaimable Aimdo mappings or count them as resident.
        allocated = torch.cuda.memory_allocated(self.device)
        reserved = torch.cuda.memory_reserved(self.device)
        available = driver_free + max(0, reserved - allocated)
        return available < (_HIGH if previous else _LOW), available

    def __call__(self, executor, *args, **kwargs):
        state = _ACTIVE.get()
        if state is None or state[0] is not self or _compiling() or _capturing(self.device):
            return executor(*args, **kwargs)
        if self.root is not None and getattr(executor, "class_obj", None) is not self.root:
            return executor(*args, **kwargs)
        original = getattr(executor, "original", None)
        if not getattr(original, "__module__", "").startswith("comfy.ldm."):
            return executor(*args, **kwargs)
        # Options are set by BaseModel for the current dynamic patcher. Never
        # enable prefetch where native ComfyUI deliberately disabled it.
        if "transformer_options" in kwargs:
            index, options = None, kwargs["transformer_options"]
        else:
            try:
                params = list(inspect.signature(original).parameters)
                index = params.index("transformer_options")
            except (TypeError, ValueError):
                return executor(*args, **kwargs)
            if index >= len(args):
                return executor(*args, **kwargs)
            options = args[index]
        if not isinstance(options, dict) or options.get("prefetch_dynamic_vbars") is not True:
            return executor(*args, **kwargs)
        try:
            low, available = self.pressure(state[1])
        except (RuntimeError, ValueError, AttributeError) as error:
            if _fatal_cuda_error(error):
                raise
            return executor(*args, **kwargs)
        state[1] = low
        state[2 if low else 3] += 1
        state[4] = min(state[4], available)
        if not low:
            return executor(*args, **kwargs)
        # Native queue=None uses the ordinary synchronous cast path. A private
        # options copy prevents the pressure decision escaping this forward.
        updated = dict(options, prefetch_dynamic_vbars=False)
        if index is None:
            kwargs = dict(kwargs, transformer_options=updated)
        else:
            args = (*args[:index], updated, *args[index + 1:])
        return executor(*args, **kwargs)


@contextmanager
def scope(policy, summary: list[str] | None = None):
    state = [policy, False, 0, 0, float("inf")] if policy else None
    token = _ACTIVE.set(state)
    try:
        yield
    finally:
        _ACTIVE.reset(token)
        if state is not None:
            low, normal = state[2:4]
            if summary is not None:
                summary.append(f"Memory: {normal} native, {low} pressure-limited"
                               + (f", min {state[4] / _MIB:.0f} MiB" if low + normal else ""))
            if low + normal:
                log.debug("[GPU Optimizer] Memory scheduler: %d native prefetch forwards, %d pressure-limited forwards; min headroom %.1f MiB",
                         normal, low, state[4] / _MIB)
            else:
                log.debug("[GPU Optimizer] Memory scheduler: no eligible native prefetch forwards")


def clear(model):
    wrappers = model.get_wrappers(KIND, KEY)
    if not any(isinstance(w, MemoryPolicy) for w in wrappers):
        return
    others = [w for w in wrappers if not isinstance(w, MemoryPolicy)]
    model.remove_wrappers_with_key(KIND, KEY)
    for wrapper in others:
        model.add_wrapper_with_key(KIND, KEY, wrapper)


def setup(model, device):
    try:
        from comfy import model_management, model_prefetch
        from comfy.patcher_extension import WrappersMP
        root = model.get_model_object("diffusion_model")
    except (ImportError, AttributeError, OSError, TypeError, KeyError):
        return None, "memory=API unavailable"
    dynamic = getattr(model, "is_dynamic", None)
    if not callable(dynamic) or not dynamic():
        return None, "memory=static patcher; native retained"
    if (getattr(WrappersMP, "DIFFUSION_MODEL", None) != KIND
            or not callable(getattr(model_prefetch, "make_prefetch_queue", None))
            or not getattr(model_management, "NUM_STREAMS", 0)
            or not callable(getattr(model_management, "device_supports_non_blocking", None))
            or not model_management.device_supports_non_blocking(device)):
        return None, "memory=native async prefetch unavailable"
    if model.get_wrappers(KIND, KEY):
        return None, "memory=existing wrapper retained"
    if not isinstance(root, torch.nn.Module):
        return None, "memory=unsupported diffusion model"
    policy = MemoryPolicy(device, root)
    model.add_wrapper_with_key(KIND, KEY, policy)
    return policy, "memory=adaptive native prefetch admission"
