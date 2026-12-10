# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

"""Experimental tuning at the prepared-weight Linear boundary, after native casts."""

import functools
import inspect
import logging
import math
import threading
import time
import types
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import is_dataclass, replace

import torch

if __package__:
    from .autotune_cache import PlanCache
    from .fusion import _source_matches, _source_tree, _has_forward_hooks
    from .fusion.kernels import _capability, _capturing, _compiling, _triton_probe_error, _fatal_cuda_error
else:
    from autotune_cache import PlanCache
    from fusion import _source_matches, _source_tree, _has_forward_hooks
    from fusion.kernels import _capability, _capturing, _compiling, _triton_probe_error, _fatal_cuda_error

log = logging.getLogger("GPUOptimizer")
_MARK = "_solricks_gemm_tuner"
_ACTIVE = ContextVar("solricks_gemm_tuner", default=None)
_MIB = 1024**2
_MAX_PROBES = 16
# Soft budget: a running CUDA call is never interrupted.
_MAX_PROBE_SECONDS = 0.5
_FAST_PROBE_SECONDS = 1.25
_MAX_VALIDATIONS = 256
_COMPARE_ELEMENTS = 8 * 1024**2
_COMPARE_RESERVE = 64 * _MIB
_MAX_CACHE_CREDIT = 1024 * _MIB
_MAX_SPLIT_CANDIDATES = 4
_HINT_BUCKET_ROWS = 256
_MAX_HINTS = 32
_MAX_HINT_HISTORY = 8
_HINT_CANDIDATES = 2
_MAX_ROWS = 131072
_MIN_FREE = 768 * _MIB
_SPEED_RATIO = 0.90
_FORMATS = {
    "int8_tensorwise": {"int8_linear", "int8_linear_tiled_weight"},
    "convrot_w4a4": {"convrot_w4a4_linear"},
    "asym_w4a8_int8": {"w4a8_int8_linear", "w4a8_packed_linear"},
    "w6a8_int8": {"w4a8_int8_linear", "w4a8_packed_linear"},
}
_LAYOUTS = {
    "int8_tensorwise": "TensorWiseINT8Layout",
    "convrot_w4a4": "TensorCoreConvRotW4A4Layout",
    "asym_w4a8_int8": "AsymW4A8Int8Layout",
    "w6a8_int8": "AsymW4A8Int8Layout",
}
# Older PyTorch builds lack FP8 dtypes; FP8 tuning is then simply not offered.
_FP8_FORMATS = {
    name: (layout, dtype) for name, layout, dtype in (
        ("float8_e4m3fn", "TensorCoreFP8E4M3Layout", getattr(torch, "float8_e4m3fn", None)),
        ("float8_e5m2", "TensorCoreFP8E5M2Layout", getattr(torch, "float8_e5m2", None)),
    ) if dtype is not None
}
_BLOCK_FORMATS = {
    "mxfp8": ("TensorCoreMXFP8Layout", "scaled_mm_mxfp8"),
    "nvfp4": ("TensorCoreNVFP4Layout", "scaled_mm_nvfp4"),
}
_NATIVE = _source_tree("""
def _forward(self, input, weight, bias):
    return torch.nn.functional.linear(input, weight, bias)
""")


_NATIVE_CAST = _source_tree("""
def forward_comfy_cast_weights(self, input):
    with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
        return torch.nn.functional.linear(input, weight, bias)
""")


def owned(value):
    return getattr(getattr(value, "__func__", None), _MARK, False) is True


def _meta(tensor):
    if tensor is None:
        return None
    return (type(tensor), tensor.dtype, tensor.device, tuple(tensor.shape), tuple(tensor.stride()))


def _exact(reference, candidate):
    if (type(reference) is not torch.Tensor or type(candidate) is not torch.Tensor
            or _meta(reference) != _meta(candidate)
            or not reference.is_contiguous() or not candidate.is_contiguous()):
        return False
    # Bound comparison scratch even when the output is several GiB. Keep the
    # reduction on-device until all chunks have been checked.
    a, b = reference.view(-1), candidate.view(-1)
    bits = {torch.float16: torch.int16, torch.bfloat16: torch.int16,
            torch.float32: torch.int32}.get(a.dtype)
    checks = []
    for start in range(0, a.numel(), _COMPARE_ELEMENTS):
        left = a[start:start + _COMPARE_ELEMENTS]
        right = b[start:start + _COMPARE_ELEMENTS]
        same = (left.view(bits) == right.view(bits)) if bits else (left == right)
        checks.append(torch.isfinite(left).all() & same.all())
    return bool(torch.stack(checks).all()) if checks else False


def _split_sizes(rows, n, k, element_size, capability=(8, 0)):
    # Align to common Tensor Core tile heights, but benchmark rather than
    # assume that a particular tile or smaller GEMM is faster.
    tile = 256 if capability[0] >= 9 else 128
    target_bytes = (256 if capability[0] >= 9 else 128) * _MIB
    target = target_bytes // max(1, (n + k) * element_size)
    def aligned(value):
        return (value // tile) * tile
    half, quarter = (rows + 1) // 2, (rows + 3) // 4
    def power(value):
        return 2 ** max(0, round(math.log2(max(1, value))))
    # Include balanced partitions, a power-of-two tile and a scratch-sized tile.
    choices = (aligned(half + tile - 1), aligned(quarter + tile - 1),
               aligned(min(target, half)), power(half), power(quarter),
               aligned((rows + 7) // 8))
    sizes = tuple(dict.fromkeys(size for size in choices
                                   if 1024 <= size < rows <= 16 * size))[:_MAX_SPLIT_CANDIDATES]
    # Only introduce additional candidates where the normal geometry has none.
    # Limit the extra work, and let the existing exactness and timing probes decide.
    if sizes or rows < 128 or rows * n * k < 128 * 1024**2:
        return sizes
    small_tile = min(tile, 64 if rows < 512 else 128)
    half = ((rows + 1) // 2 // small_tile) * small_tile
    quarter = ((rows + 3) // 4 // small_tile) * small_tile
    return tuple(dict.fromkeys(size for size in (half, quarter)
                               if small_tile <= size < rows <= 16 * size))[:2]


def _memory_required(x, weight, plan=None, validation=True, stream_validation=False):
    rows = x.numel() // x.shape[-1]
    input_bytes = x.numel() * x.element_size()
    output_bytes = rows * weight.shape[0] * x.element_size()
    # A probe owns a full reference and a candidate output. A Split-M run
    # also needs one temporary output tile. The native baseline does not
    # need that tile; each candidate is admitted using its own estimate.
    tile_rows = min(rows, plan[1]) if plan and plan[0] == "split" else 0
    tile_bytes = tile_rows * weight.shape[0] * x.element_size()
    quantized = getattr(weight, "_qdata", None) is not None
    # Allow for prepared-weight decoding, activation quantization and a
    # flattening copy for non-viewable input. Backend-private workspaces are
    # not precisely knowable; keep headroom and the existing OOM fallback.
    weight_scratch = weight.numel() * x.element_size() if quantized else 0
    extra_input = 2 * input_bytes
    if validation:
        # Per-layer Split-M validation compares each tile against native output
        # without allocating a second full output. Timing still measures the real plan.
        outputs = output_bytes if stream_validation and tile_rows else 2 * output_bytes
        return outputs + tile_bytes + extra_input + weight_scratch + _COMPARE_RESERVE
    return output_bytes + tile_bytes + extra_input + weight_scratch


def _available_budget(free, total, reserved, allocated):
    # Only a bounded portion of idle allocator memory is counted; neither
    # Dynamic VRAM's evictable weights nor the entire reserved pool is free.
    credit = min(max(0, reserved - allocated), _MAX_CACHE_CREDIT)
    reserve = max(_MIN_FREE, total // 32)
    return max(0, min(total, free + credit) - reserve)


def _split_input(x, rows, fp8=False):
    if fp8:
        # Slice the stored FP8 codes; never re-quantize a chunk or recompute its scale.
        flat = x._qdata

        def chunk(start):
            data = flat[start:start + rows]
            return type(x)(data, x._layout_cls, replace(x._params, orig_shape=tuple(data.shape)))
    else:
        flat = x.reshape(-1, x.shape[-1])

        def chunk(start):
            return flat[start:start + rows]

    return flat, chunk


def _split_rows(native, x, weight, bias, rows, fp8=False):
    flat, chunk = _split_input(x, rows, fp8)
    first = native(chunk(0), weight, bias)
    result = first.new_empty((flat.shape[0], first.shape[-1]))
    result[:rows].copy_(first)
    del first
    for start in range(rows, flat.shape[0], rows):
        result[start:start + rows].copy_(native(chunk(start), weight, bias))
    return result.reshape(*x.shape[:-1], result.shape[-1])


def _validate_split(native, x, weight, bias, rows, reference, fp8=False):
    expected = (*x.shape[:-1], weight.shape[0])
    if (type(reference) is not torch.Tensor or tuple(reference.shape) != expected
            or not reference.is_contiguous() or reference.dtype != x.dtype
            or reference.device != x.device):
        return False
    flat, chunk = _split_input(x, rows, fp8)
    ref = reference.view(-1, weight.shape[0])
    # Validate every row, including the tail. No sampled or tolerance-based check.
    for start in range(0, flat.shape[0], rows):
        out = native(chunk(start), weight, bias)
        valid = _exact(ref[start:start + rows], out)
        del out
        if not valid:
            return False
    return True


def _precision_policy():
    matmul = torch.backends.cuda.matmul
    # Read the active policy only. Keep cached validation separate when it changes.
    return (torch.get_float32_matmul_precision(),
            getattr(torch.backends, "fp32_precision", None),
            getattr(matmul, "fp32_precision", None),
            getattr(matmul, "allow_fp16_reduced_precision_reduction", None),
            getattr(matmul, "allow_bf16_reduced_precision_reduction", None))


class _NativeKernelUnavailable(RuntimeError):
    pass


def _recoverable(error):
    if isinstance(error, _NativeKernelUnavailable):
        return True
    if _fatal_cuda_error(error):
        return False
    if _triton_probe_error(error):
        return True
    return (type(error).__module__ == "comfy_kitchen.exceptions"
            and type(error).__name__ in {"BackendNotFoundError", "BackendNotImplementedError", "NoCapableBackendError"})


def _timed(fn, device):
    with torch.cuda.device(device):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        output = fn()
        end.record()
        end.synchronize()
        return output, start.elapsed_time(end)


def _registry_state(registry):
    # Preserve external backend overrides.
    if registry is None:
        return None
    public = getattr(registry, "selection_state", None)
    if callable(public):
        state = public()
    else:
        # comfy-kitchen 0.2.41 has the same selection fields, but not the
        # public snapshot API. Read its known registry layout without mutation.
        cls = type(registry)
        if (cls.__module__, cls.__name__) != ("comfy_kitchen.registry", "BackendRegistry"):
            return None
        fields = vars(registry)
        priority, backends = fields.get("_priority"), fields.get("_backends")
        disabled, local = fields.get("_disabled"), fields.get("_thread_local")
        if (not isinstance(priority, (list, tuple)) or not isinstance(backends, dict)
                or not isinstance(disabled, (set, frozenset)) or not isinstance(local, threading.local)):
            return None
        state = (tuple(priority), frozenset(backends), frozenset(disabled),
                 getattr(local, "backend_override", None))
    if (not isinstance(state, tuple) or len(state) != 4 or state[-1] is not None
            or not isinstance(state[0], tuple) or not isinstance(state[1], frozenset)
            or not isinstance(state[2], frozenset)):
        return None
    return state


def _fp8_layout(tensor, fmt, device, dtype):
    layout, storage_dtype = _FP8_FORMATS[fmt]
    params = getattr(tensor, "_params", None)
    data = getattr(tensor, "_qdata", None)
    scale = getattr(params, "scale", None)
    if (getattr(tensor, "_layout_cls", None) not in (layout, "TensorCoreFP8Layout")
            or not is_dataclass(params) or not type(params).__module__.startswith("comfy_kitchen.tensor.")
            or getattr(params, "orig_dtype", None) != dtype
            or tuple(getattr(params, "orig_shape", ())) != tuple(tensor.shape)
            or type(data) is not torch.Tensor or data.device != device or data.dtype != storage_dtype
            or data.ndim != 2 or tuple(data.shape) != tuple(tensor.shape) or not data.is_contiguous()
            or not isinstance(scale, torch.Tensor) or scale.numel() != 1 or scale.device != device
            or scale.dtype != torch.float32):
        return None
    return (type(params), tensor._layout_cls, _meta(data), _meta(scale))


def _block_layout(tensor, fmt, device, dtype):
    layout, _ = _BLOCK_FORMATS[fmt]
    params = getattr(tensor, "_params", None)
    data = getattr(tensor, "_qdata", None)
    if (getattr(tensor, "_layout_cls", None) != layout
            or not is_dataclass(params) or not type(params).__module__.startswith("comfy_kitchen.tensor.")
            or getattr(params, "transposed", True)
            or getattr(params, "orig_dtype", None) != dtype
            or tuple(getattr(params, "orig_shape", ())) != tuple(tensor.shape)
            or tensor.ndim != 2 or type(data) is not torch.Tensor
            or data.device != device or not data.is_contiguous()):
        return None
    m, k = tensor.shape
    fp8 = fmt == "mxfp8"
    block = 32 if fp8 else 16
    storage_dtype = getattr(torch, "float8_e4m3fn", None) if fp8 else torch.uint8
    scale_dtype = getattr(torch, "float8_e8m0fnu" if fp8 else "float8_e4m3fn", None)
    # Start with unpadded operands; the scalar-scale Split-M path cannot slice swizzled scales.
    if (m % block or k % 32 or data.dtype != storage_dtype
            or tuple(data.shape) != (m, k if fp8 else k // 2)):
        return None
    scale = getattr(params, "scale" if fp8 else "block_scale", None)
    scale_shape = (((m + 127) // 128) * 128, ((k // block + 3) // 4) * 4)
    if (type(scale) is not torch.Tensor or scale.device != device or scale.dtype != scale_dtype
            or tuple(scale.shape) != scale_shape or not scale.is_contiguous()):
        return None
    scalar = None if fp8 else getattr(params, "scale", None)
    if not fp8 and (type(scalar) is not torch.Tensor or scalar.device != device
                    or scalar.dtype != torch.float32 or scalar.numel() != 1):
        return None
    return (type(params), layout, _meta(data), _meta(scale), _meta(scalar))


def _block_backend_available(fmt, backend):
    if backend == "cuda":
        return True
    if backend != "eager":
        return False
    # Modern comfy-kitchen's eager scaled GEMM uses PyTorch's native scaled_mm.
    # Older builds can emulate/dequantize, so don't offer those as hardware plans.
    functional = torch.nn.functional
    scaling = getattr(functional, "ScalingType", None)
    swizzle = getattr(functional, "SwizzleType", None)
    return (callable(getattr(functional, "scaled_mm", None))
            and hasattr(scaling, "BlockWise1x32" if fmt == "mxfp8" else "BlockWise1x16")
            and hasattr(swizzle, "SWIZZLE_32_4_4")
            and (fmt != "nvfp4" or getattr(torch, "float4_e2m1fn_x2", None) is not None))


def _native_cache_key(hardware_fast, key, candidates):
    # A native win means every current candidate lost. The ordering of these
    # candidates is immaterial, but all layout, registry and precision fields
    # remain exact. Never generalize a native win to a different geometry.
    return ("native", (hardware_fast, key), frozenset(candidates))


class GemmTuner:
    def __init__(self, device, quant_type, registry, prefetch, owner=None):
        self.device = device
        self.quant_type = quant_type
        self.registry = registry
        self.prefetch = prefetch
        self.owner = owner
        self.hardware_fast = False
        self.native_kernel_calls = 0
        self._int8_api = None
        self._int8_signature = None
        self.plans = {}
        self.disk_cache = PlanCache(device, "gemm")
        self.restored_plans = set()
        self.disk_checked = set()
        self.native_measured = set()
        self.session_ram_hits = set()
        self.session_prior_plans = set()
        self.session_probe_layouts = []
        self.no_candidate_keys = set()
        self.hints = {}
        self.lock = threading.Lock()
        self.validated = {}
        self.rejections = Counter()
        self.examples = {}
        self.last_budget = None
        self.probe_seconds = 0.0
        self.probe_budget_start = 0.0
        self.probes = self.calls = self.native_calls = self.validations = self.graph_skips = 0

    def __deepcopy__(self, memo):
        # Shared adapter and ownership token.
        memo[id(self)] = self
        return self

    def matches(self, patcher):
        return (patcher is not None and self.owner is not None
                and getattr(patcher, "patches_uuid", None) == self.owner)

    def _reject(self, reason, x=None, weight=None):
        self.rejections[reason] += 1
        if x is not None and weight is not None and reason not in self.examples:
            # Store metadata only, never retain a tensor or its storage.
            self.examples[reason] = (f"input={tuple(x.shape)} {x.dtype} stride={tuple(x.stride())}; "
                                     f"weight={tuple(weight.shape)} {weight.dtype}")
        return None

    def _budget(self):
        return _FAST_PROBE_SECONDS if self.hardware_fast else _MAX_PROBE_SECONDS

    def _layout(self, module, x, weight, bias):
        quant_x = isinstance(x, self.quant_type)
        # Fast spends its probe budget on actual quantized compute backends,
        # not Split-M of already optimized ordinary cuBLAS matmuls.
        if self.hardware_fast and not isinstance(weight, self.quant_type):
            return self._reject("fast-native-floating")
        if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
            return self._reject("tensor-type")
        if not (type(x) is torch.Tensor or quant_x):
            return self._reject("tensor-type")
        if x.ndim < 2 or weight.ndim != 2:
            return self._reject("tensor-rank", x, weight)
        if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return self._reject("tensor-dtype", x, weight)
        if x.device != self.device or weight.device != x.device:
            return self._reject("tensor-device", x, weight)
        if weight.shape[1] != x.shape[-1] or x.numel() == 0:
            return self._reject("tensor-shape", x, weight)
        # Strided dense activations (including higher-rank tensors) can be
        # flattened for row-independent linear math. Reject sparse and other
        # exotic layouts; FP8 storage has its own stricter validation below.
        if not quant_x and x.layout != torch.strided:
            return self._reject("activation-layout")
        if (torch.is_grad_enabled() or torch.is_autocast_enabled() or _compiling()
                or x.requires_grad):
            return self._reject("training-or-compile")
        if (any(getattr(module, name, False) for name in (
                "weight_function", "bias_function", "comfy_force_cast_weights", "comfy_force_forward"))
                or _has_forward_hooks(module)
                or torch.nn.functional.linear is not getattr(getattr(torch._C, "_nn", None), "linear", None)):
            return self._reject("external-patch-or-hook")
        if bias is not None and (bias.device != x.device or bias.dtype != x.dtype
                                 or tuple(bias.shape) != (weight.shape[0],)):
            return self._reject("bias-layout")
        rows = x.numel() // x.shape[-1]
        # Narrow FP32 projections (such as H3 audio/text inputs) are eligible
        # without casting to a lower precision. Quantized formats keep their old bounds.
        min_k = 64 if x.dtype == torch.float32 else 256
        if (rows < 128 or (rows < 512 and rows * x.shape[-1] * weight.shape[0] < 128 * 1024**2)) or rows > _MAX_ROWS or x.shape[-1] < min_k or weight.shape[0] < 256:
            return self._reject("matrix-size")
        if _capturing(self.device):
            return self._reject("cuda-capture")
        # Native allocation recording owns allocation lifetimes. Do not probe or
        # switch GEMM shapes inside its graph without a supported integration API.
        recording = getattr(self.prefetch, "malloc_graph_recording", None)
        if callable(recording) and recording():
            self.graph_skips += 1
            return self._reject("native-allocation-graph")
        quantized = isinstance(weight, self.quant_type)
        fmt = getattr(module, "quant_format", None) if quantized else "float"
        if quantized:
            if x.dtype == torch.float32:
                return self._reject("quantized-fp32-policy")
            if getattr(module, "_full_precision_mm", False):
                return self._reject("full-precision-policy")
            if fmt not in _FORMATS and fmt not in _FP8_FORMATS and fmt not in _BLOCK_FORMATS:
                return self._reject("unsupported-quant-format")
            state = _registry_state(self.registry)
            if state is None:
                return self._reject("registry-or-backend-override")
            if fmt in _FP8_FORMATS:
                # Native FP8 requires hardware support and both prepared operands
                # to carry compatible scalar-scale FP8 storage. Never force emulation.
                if _capability(self.device) < (8, 9):
                    return self._reject("fp8-hardware")
                if type(x) is not self.quant_type or x.ndim != 2:
                    return self._reject("fp8-activation-layout")
                activation = _fp8_layout(x, fmt, x.device, x.dtype)
                prepared = _fp8_layout(weight, fmt, x.device, x.dtype)
                if activation is None or prepared is None:
                    return self._reject("fp8-storage-layout")
                layout = (activation, prepared)
            elif fmt in _BLOCK_FORMATS:
                if _capability(self.device) < (10, 0):
                    return self._reject("block-gemm-hardware")
                if type(x) is not self.quant_type or type(weight) is not self.quant_type:
                    return self._reject("block-gemm-activation-layout")
                if bias is not None and (type(bias) not in (torch.Tensor, torch.nn.Parameter)
                                         or not bias.is_contiguous()):
                    return self._reject("block-gemm-bias-layout")
                activation = _block_layout(x, fmt, x.device, x.dtype)
                prepared = _block_layout(weight, fmt, x.device, x.dtype)
                if activation is None or prepared is None:
                    return self._reject("block-gemm-storage-layout")
                layout = (activation, prepared)
            else:
                if quant_x:
                    return self._reject("quantized-activation")
                params = getattr(weight, "_params", None)
                qdata = getattr(weight, "_qdata", None)
                if (params is None or not isinstance(qdata, torch.Tensor) or qdata.device != x.device
                        or getattr(weight, "_layout_cls", None) != _LAYOUTS[fmt]
                        or not type(params).__module__.startswith("comfy_kitchen.tensor.")
                        or getattr(params, "transposed", False)
                        or getattr(params, "orig_dtype", x.dtype) != x.dtype
                        or getattr(params, "is_weight", True) is not True):
                    return self._reject("quantized-storage-layout")
                # Native row-wise activation quantization preserves stored weights
                # and scales across Split-M. Each layer still requires exact validation.
                layout = (type(params), _meta(qdata), tuple(
                    (name, getattr(params, name, None)) for name in (
                        "convrot", "convrot_groupsize", "group_size", "quant_group_size",
                        "linear_dtype", "orig_dtype", "tiled", "mma_packed")
                ), tuple(_meta(getattr(params, name, None)) for name in (
                    "scale", "s_channel", "codebook", "correction", "decode_lut")))
        else:
            if (quant_x or type(weight) not in (torch.Tensor, torch.nn.Parameter)
                    or weight.dtype != x.dtype or weight.layout != torch.strided):
                return self._reject("floating-storage-layout")
            state, layout = None, None
        return fmt, state, layout, _meta(x), _meta(weight), _meta(bias), _precision_policy()

    def _hardware_candidates(self, fmt, state, x, weight, capability):
        # Work with the checkpoint's prepared storage, not dequantized copies
        # or a newly quantized model. Registry constraints remain authoritative.
        if fmt == "float" or weight is None or x.ndim != 2 or capability < (7, 5):
            return ()
        if fmt in _FP8_FORMATS:
            if capability >= (8, 9) and callable(getattr(torch, "_scaled_mm", None)):
                return (("fp8_tensorcore", 0),)
            return ()
        if state is None:
            return ()
        if fmt in _BLOCK_FORMATS:
            if capability < (10, 0) or not callable(getattr(self.registry, "get_implementation", None)):
                return ()
            info = self.registry.list_backends()
            operation = _BLOCK_FORMATS[fmt][1]
            return tuple(("block_tensorcore", (fmt, name)) for name in state[0]
                         if name in state[1] and name not in state[2]
                         and _block_backend_available(fmt, name)
                         and info.get(name, {}).get("available") and not info[name].get("disabled")
                         and operation in info[name].get("capabilities", ()))
        info = self.registry.list_backends()
        allowed = {"cuda", "cublas"} | ({"triton"} if capability >= (8, 0) else set())
        ops = _FORMATS.get(fmt, set())
        candidates = []
        for name in state[0]:
            backend = info.get(name, {})
            if (name not in allowed or not backend.get("available") or backend.get("disabled")
                    or not ops.intersection(backend.get("capabilities", ()))):
                continue
            if fmt == "int8_tensorwise":
                params = weight._params
                operation = "int8_linear_tiled_weight" if getattr(params, "tiled", False) else "int8_linear"
                if operation in backend.get("capabilities", ()):
                    candidates.append(("int8_tensorcore", name))
            else:
                # ConvRot W4A4 and grouped low-bit weights retain their native
                # fused decode/quantize/GEMM implementation and stored scales.
                candidates.append(("backend", name))
        return tuple(candidates)

    def _candidates(self, key, x, weight=None):
        fmt, state = key[:2]
        rows = x.numel() // x.shape[-1]
        capability = _capability(self.device)
        if self.hardware_fast or fmt in _BLOCK_FORMATS:
            return self._hardware_candidates(fmt, state, x, weight, capability)
        n = weight.shape[0] if weight is not None else x.shape[-1]
        chunks = tuple(("split", size) for size in
                       _split_sizes(rows, n, x.shape[-1], x.element_size(), capability))
        if fmt == "float":
            # Flattening a strided batch can avoid a batched matmul path. The
            # copy (if needed) is included in timing and exact validation.
            if x.ndim > 2 and not x.is_contiguous():
                return (("flatten", 0),) + chunks
            return chunks
        if fmt in _FP8_FORMATS:
            return chunks
        # The registry is thread-local and honors each operation's own constraints.
        # No eager fallback due to OOM risk.
        info = self.registry.list_backends()
        priority = state[0]
        eligible = [name for name in priority if name in info and info[name].get("available")
                    and not info[name].get("disabled")
                    and _FORMATS[fmt].intersection(info[name].get("capabilities", ()))]
        return tuple(("backend", name) for name in eligible[1:] if name in ("cuda", "triton", "cublas")) + chunks

    def _hint_key(self, key, x, weight):
        rows = x.numel() // x.shape[-1]
        # Similar row counts share candidate suggestions only. Exact plan and
        # per-layer validation keys still include the entire tensor geometry.
        return (key[:2], _meta(weight), x.dtype, x.device, x.ndim,
                x.shape[-1], rows // _HINT_BUCKET_ROWS, _precision_policy())

    def _hint_candidates(self, key, x, weight, candidates):
        ordered = self.hints.get(self._hint_key(key, x, weight), ())
        preferred = tuple(plan for plan in ordered if plan in candidates)
        if len(preferred) < _HINT_CANDIDATES:
            return candidates
        selected = preferred[:_HINT_CANDIDATES]
        # Keep one unseen shape-specific candidate when available.
        novel = next((plan for plan in candidates if plan not in ordered), None)
        if novel is not None:
            selected += (novel,)
        if len(selected) < len(candidates):
            log.debug("[GPU Optimizer] GEMM geometry hint: %d/%d candidates; fresh validation required",
                     len(selected), len(candidates))
        return selected

    def _remember_hint(self, key, x, weight, measured):
        if not measured:
            return
        hint = self._hint_key(key, x, weight)
        if hint not in self.hints and len(self.hints) >= _MAX_HINTS:
            self.hints.pop(next(iter(self.hints)))
        previous = self.hints.get(hint, ())
        ranked = tuple(plan for _, plan in sorted(measured, key=lambda item: item[0]))
        self.hints[hint] = (ranked + tuple(plan for plan in previous if plan not in ranked))[:_MAX_HINT_HISTORY]

    def _validate(self, plan, native, x, weight, bias, reference):
        if plan[0] == "split":
            return _validate_split(native, x, weight, bias, plan[1], reference,
                                   fp8=isinstance(x, self.quant_type))
        out = self._run(plan, native, x, weight, bias)
        return _exact(reference, out)

    def _run(self, plan, native, x, weight, bias):
        if plan[0] == "int8_tensorcore":
            # Native CUDA/CUTLASS/cuBLASLt or Triton INT8 GEMM. Preserve ConvRot,
            # tiled storage, scales and bias exactly as the tensor layout does.
            try:
                import comfy_kitchen as ck
                fn = ck.int8_linear
                params = weight._params
                tiled = bool(getattr(params, "tiled", False))
                if fn is not self._int8_api:
                    self._int8_signature = inspect.signature(fn)
                    self._int8_api = fn
                signature = self._int8_signature.parameters
                if tiled and "weight_tiled" not in signature:
                    raise _NativeKernelUnavailable("native tiled INT8 API unavailable")
                kwargs = dict(bias=bias, out_dtype=x.dtype,
                              convrot=bool(getattr(params, "convrot", False)),
                              convrot_groupsize=int(getattr(params, "convrot_groupsize", 256)))
                if "weight_tiled" in signature:
                    kwargs["weight_tiled"] = tiled
                # A nonstandard API must not be used in a real forward.
                # Signature checked on the first invocation only; subsequent
                # calls use the previously selected and validated backend.
                if fn is not getattr(self, "_int8_bound", None):
                    self._int8_signature.bind(x, weight._qdata, params.scale, **kwargs)
                    self._int8_bound = fn
            except (ImportError, AttributeError, TypeError, ValueError) as error:
                raise _NativeKernelUnavailable(str(error)) from error
            with self.registry.use_backend(plan[1]):
                return fn(x.contiguous(), weight._qdata.contiguous(), params.scale, **kwargs)
        if plan[0] == "block_tensorcore":
            fmt, backend = plan[1]
            operation = _BLOCK_FORMATS[fmt][1]
            params_a, params_b = x._params, weight._params
            kwargs = dict(a=x._qdata, b=weight._qdata, bias=bias, out_dtype=x.dtype)
            if fmt == "mxfp8":
                kwargs.update(block_scale_a=params_a.scale, block_scale_b=params_b.scale)
            else:
                kwargs.update(tensor_scale_a=params_a.scale, tensor_scale_b=params_b.scale,
                              block_scale_a=params_a.block_scale, block_scale_b=params_b.block_scale)
            try:
                # Explicit implementation lookup validates backend constraints without auto-fallback.
                impl = self.registry.get_implementation(operation, backend=backend, kwargs=kwargs)
                expected_module = ("comfy_kitchen.backends.eager.quantization" if backend == "eager"
                                   else "comfy_kitchen.backends.cuda")
                if getattr(impl, "__module__", None) != expected_module:
                    raise _NativeKernelUnavailable("unrecognized block GEMM implementation")
                if backend == "cuda":
                    return impl(**kwargs)
                # Use the modern native scaled_mm directly, not an older eager
                # backend's potentially dequantizing implementation.
                functional = torch.nn.functional
                scaling, swizzle = functional.ScalingType, functional.SwizzleType
                if fmt == "mxfp8":
                    a, b = kwargs["a"], kwargs["b"]
                    scale_a, scale_b = params_a.scale, params_b.scale
                    recipe, order = scaling.BlockWise1x32, swizzle.SWIZZLE_32_4_4
                else:
                    a = kwargs["a"].view(torch.float4_e2m1fn_x2)
                    b = kwargs["b"].view(torch.float4_e2m1fn_x2)
                    scale_a = [params_a.block_scale.view(-1), params_a.scale]
                    scale_b = [params_b.block_scale.view(-1), params_b.scale]
                    recipe = [scaling.BlockWise1x16, scaling.TensorWise]
                    order = [swizzle.SWIZZLE_32_4_4, swizzle.NO_SWIZZLE]
                return functional.scaled_mm(a, b.t(), scale_a=scale_a, scale_b=scale_b,
                    scale_recipe_a=recipe, scale_recipe_b=recipe, swizzle_a=order, swizzle_b=order,
                    bias=bias, output_dtype=x.dtype, use_fast_accum=False)
            except (AttributeError, TypeError) as error:
                if _fatal_cuda_error(error):
                    raise
                raise _NativeKernelUnavailable(str(error)) from error
            except RuntimeError as error:
                if not _fatal_cuda_error(error) and any(token in str(error).lower() for token in (
                        "cublas_status_not_supported", "cublas_status_arch_mismatch")):
                    raise _NativeKernelUnavailable(str(error)) from error
                raise
        if plan[0] == "fp8_tensorcore":
            # Direct native FP8 Tensor Core GEMM, only on SM89+ and the
            # validated scalar-scale FP8 storage layout. No requantization.
            try:
                out = torch._scaled_mm(x._qdata, weight._qdata.t(),
                    scale_a=x._params.scale, scale_b=weight._params.scale,
                    bias=bias, out_dtype=x.dtype, use_fast_accum=False)
            except (AttributeError, TypeError) as error:
                raise _NativeKernelUnavailable(str(error)) from error
            return out[0] if isinstance(out, tuple) else out
        if plan[0] == "split":
            return _split_rows(native, x, weight, bias, plan[1],
                               fp8=isinstance(x, self.quant_type))
        if plan[0] == "flatten":
            out = native(x.reshape(-1, x.shape[-1]), weight, bias)
            return out.reshape(*x.shape[:-1], weight.shape[0])
        with self.registry.use_backend(plan[1]):
            return native(x, weight, bias)

    def _room(self, x, weight, plan=None, validation=True, stream_validation=False):
        required = _memory_required(x, weight, plan, validation, stream_validation)
        try:
            free, total = torch.cuda.mem_get_info(self.device)
            reserved = torch.cuda.memory_reserved(self.device)
            allocated = torch.cuda.memory_allocated(self.device)
        except (RuntimeError, ValueError, AttributeError) as error:
            if _fatal_cuda_error(error):
                raise
            self.last_budget = None
            return False
        available = _available_budget(free, total, reserved, allocated)
        self.last_budget = (required, available)
        return available >= required

    def _reject_memory(self, reason, x, weight):
        self._reject(reason, x, weight)
        if self.last_budget is not None and reason in self.examples and "required=" not in self.examples[reason]:
            required, available = self.last_budget
            self.examples[reason] += f"; required={required / _MIB:.1f} MiB available={available / _MIB:.1f} MiB"

    def _probe(self, key, native, x, weight, bias, reference, candidates=None):
        start = time.perf_counter()
        self.probes += 1
        self.plans[key] = None
        self.native_measured.discard(key)
        best = None
        baseline = []
        outcomes = Counter()
        candidate_details = []
        measured = []

        def native_time():
            out, ms = _timed(lambda: native(x, weight, bias), self.device)
            del out
            if math.isfinite(ms) and ms > 0:
                baseline.append(ms)
                return True
            return False

        def candidate_time(plan, screen=False):
            out, ms = _timed(lambda: self._run(plan, native, x, weight, bias), self.device)
            if not math.isfinite(ms) or ms <= 0:
                return None
            # A slow candidate cannot be selected. Avoid a full output
            # comparison and a second run for a plan that already lost.
            if screen and ms >= min(baseline) * _SPEED_RATIO:
                return ms
            valid = _exact(reference, out)
            del out
            return ms if valid else None

        try:
            # Warm native independently of the sampler's first call. Benchmark
            # both paths in alternating order so a cold/boosting GPU does not
            # systematically favour the last candidate.
            for _ in range(2):
                out = native(x, weight, bias)
                del out
            if not native_time() or not native_time():
                return None
            candidates = tuple(self._candidates(key, x, weight) if candidates is None else candidates)
            for index, plan in enumerate(candidates):
                if index and self.probe_seconds - self.probe_budget_start + time.perf_counter() - start >= self._budget():
                    outcomes["probe-time-budget"] += 1
                    break
                try:
                    out = self._run(plan, native, x, weight, bias)
                    del out
                    # Screen once, then retain paired timing and exact checks
                    # for candidates that could actually beat the native path.
                    if not native_time():
                        return None
                    first = candidate_time(plan, screen=True)
                    if first is not None and first >= min(baseline) * _SPEED_RATIO:
                        outcomes["below-speed-threshold"] += 1
                        candidate_details.append(f"{plan[0]}/{plan[1]}={first:.3f}ms (screened)")
                        continue
                    second = candidate_time(plan) if first is not None else None
                    if not native_time():
                        return None
                    if first is None or second is None:
                        outcomes["inexact-or-invalid-timing"] += 1
                        candidate_details.append(f"{plan[0]}/{plan[1]}=rejected")
                        continue
                    ms = max(first, second)
                    measured.append((ms, plan))
                    candidate_details.append(f"{plan[0]}/{plan[1]}={ms:.3f}ms")
                except Exception as error:
                    if not _recoverable(error):
                        raise
                    outcomes["unavailable"] += 1
                    log.debug("[GPU Optimizer] GEMM candidate unavailable: %s", error)
            # Compare to the fastest warmed native measurement across all pairs.
            # Confirm a prospective winner once more; a noisy first win is not enough.
            best_ms = min(baseline)
            for ms, plan in sorted(measured, key=lambda item: item[0]):
                if ms >= min(baseline) * _SPEED_RATIO:
                    break
                try:
                    if not native_time():
                        return None
                    confirmed = candidate_time(plan)
                    if not native_time():
                        return None
                    if confirmed is not None and max(ms, confirmed) < min(baseline) * _SPEED_RATIO:
                        best, best_ms = plan, max(ms, confirmed)
                        break
                    outcomes["confirmation-rejected"] += 1
                except Exception as error:
                    if not _recoverable(error):
                        raise
                    outcomes["confirmation-unavailable"] += 1
            for ms, plan in measured:
                if plan == best:
                    outcomes["faster"] += 1
                elif ms >= min(baseline) * _SPEED_RATIO:
                    outcomes["below-speed-threshold"] += 1
                else:
                    outcomes["not-selected"] += 1
            self._remember_hint(key, x, weight, measured)
            self.plans[key] = best
            if (best is None and candidates and
                    outcomes == Counter({"below-speed-threshold": len(candidates)})):
                self.native_measured.add(key)
            log.debug("[GPU Optimizer] GEMM %s M=%d N=%d K=%d: %.3f -> %.3f ms (%s)",
                     key[0], x.numel() // x.shape[-1], weight.shape[0], x.shape[-1],
                     min(baseline), best_ms if best is not None else min(baseline), best or "native")
            if outcomes:
                log.debug("[GPU Optimizer] GEMM probe outcomes: %s", " | ".join(
                    f"{name}={count}" for name, count in outcomes.items()))
            if candidate_details:
                log.debug("[GPU Optimizer] GEMM candidates: %s", " | ".join(candidate_details))
            return best
        except Exception as error:
            if not _recoverable(error):
                raise
            log.debug("[GPU Optimizer] GEMM probe skipped: %s", error)
            return None
        finally:
            self.probe_seconds += time.perf_counter() - start

    def __call__(self, path, module, native, x, weight, bias):
        key = self._layout(module, x, weight, bias)
        if key is None:
            self.native_calls += 1
            return native(x, weight, bias)
        if key in self.session_prior_plans:
            self.session_ram_hits.add(key)
        candidates = None
        if (key not in self.plans and len(self.plans) < 64 and key not in self.disk_checked
                and len(self.disk_checked) < 256 and self.disk_cache.available()):
            # Limit lookups even when live memory or the probe budget is exhausted.
            self.disk_checked.add(key)
            cache_key = (self.hardware_fast, key)
            if self.disk_cache.has_file():
                candidates = self._candidates(key, x, weight)
                saved = self.disk_cache.lookup(cache_key, candidates)
                if saved is not None:
                    self.plans[key] = saved
                    self.restored_plans.add(key)
                elif candidates and self.disk_cache.lookup(_native_cache_key(self.hardware_fast, key, candidates), ("native",)) == "native":
                    self.plans[key] = None
                    self.native_measured.add(key)
                    self.disk_cache.accepted()
        if key not in self.plans:
            if self.probes >= _MAX_PROBES or len(self.plans) >= 64:
                self._reject("probe-budget")
                self.native_calls += 1
                return native(x, weight, bias)
            if self.probe_seconds - self.probe_budget_start >= self._budget():
                self._reject("probe-time-budget")
                self.native_calls += 1
                return native(x, weight, bias)
            if candidates is None:
                candidates = self._candidates(key, x, weight)
            if not candidates:
                self._reject("no-candidate")
                self.no_candidate_keys.add(key)
                self.plans[key] = None
                self.native_calls += 1
                return native(x, weight, bias)
            full_candidates = tuple(candidates)
            if not self._room(x, weight):
                self._reject_memory("probe-memory", x, weight)
                self.native_calls += 1
                return native(x, weight, bias)
            if self.last_budget is not None:
                available = self.last_budget[1]
                admitted = tuple(plan for plan in candidates
                                 if _memory_required(x, weight, plan) <= available)
                if not admitted:
                    self.last_budget = (min(_memory_required(x, weight, plan) for plan in candidates), available)
                    self._reject_memory("candidate-memory", x, weight)
                    self.native_calls += 1
                    return native(x, weight, bias)
                if len(admitted) != len(candidates):
                    log.debug("[GPU Optimizer] GEMM memory admission M=%d N=%d: %d/%d candidates fit %.1f MiB budget",
                             x.numel() // x.shape[-1], weight.shape[0], len(admitted), len(candidates), available / _MIB)
                candidates = admitted
            candidates = self._hint_candidates(key, x, weight, candidates)
            reference = native(x, weight, bias)
            self.session_probe_layouts.append(f"{key[0]}:{x.numel() // x.shape[-1]}x{weight.shape[0]}x{x.shape[-1]}")
            plan = self._probe(key, native, x, weight, bias, reference, candidates)
            if plan is not None and len(self.validated) < _MAX_VALIDATIONS:
                self.validated[(path, key)] = True
                self.disk_cache.record((self.hardware_fast, key), plan)
            elif key in self.native_measured and set(candidates) == set(full_candidates):
                # Only a complete speed-based native win is portable. A memory,
                # time-budget, numerical or backend rejection is not a decision.
                self.disk_cache.record(_native_cache_key(self.hardware_fast, key, full_candidates), "native")
            self.native_calls += 1
            return reference
        plan = self.plans[key]
        if plan is None:
            self._reject("cached-no-candidate" if key in self.no_candidate_keys else "native-plan")
            self.native_calls += 1
            return native(x, weight, bias)
        validation_key = (path, key)
        if validation_key not in self.validated:
            # A shape match across layers is not a numerical proof for new weights.
            if len(self.validated) >= _MAX_VALIDATIONS:
                self._reject("layer-validation-budget")
                self.native_calls += 1
                return native(x, weight, bias)
            if not self._room(x, weight, plan, stream_validation=True):
                self._reject_memory("layer-validation-memory", x, weight)
                self.native_calls += 1
                return native(x, weight, bias)
            reference = native(x, weight, bias)
            valid = False
            try:
                valid = self._validate(plan, native, x, weight, bias, reference)
            except Exception as error:
                if not _recoverable(error):
                    raise
            self.validations += 1
            self.validated[validation_key] = valid
            if key in self.restored_plans:
                if valid:
                    self.disk_cache.accepted()
                else:
                    self.disk_cache.discard((self.hardware_fast, key))
            self.native_calls += 1
            return reference
        if not self.validated[validation_key]:
            self._reject("layer-validation-failed")
            self.native_calls += 1
            return native(x, weight, bias)
        if not self._room(x, weight, plan, validation=False):
            self._reject_memory("dispatch-memory", x, weight)
            self.native_calls += 1
            return native(x, weight, bias)
        try:
            out = self._run(plan, native, x, weight, bias)
            expected = (*x.shape[:-1], weight.shape[0])
            if (isinstance(out, torch.Tensor) and tuple(out.shape) == expected
                    and out.dtype == x.dtype and out.device == x.device):
                self.calls += 1
                if plan[0] in ("int8_tensorcore", "fp8_tensorcore", "block_tensorcore", "backend"):
                    self.native_kernel_calls += 1
                return out
            del out
        except Exception as error:
            if not _recoverable(error):
                raise
        self.validated[validation_key] = False
        self.native_calls += 1
        return native(x, weight, bias)


@contextmanager
def scope(tuner, summary: list[str] | None = None):
    if tuner is not None and not tuner.lock.acquire(blocking=False):
        tuner = None
    token = _ACTIVE.set(tuner)
    before = (tuner.calls, tuner.native_calls, tuner.probes, tuner.validations, tuner.graph_skips) if tuner else None
    rejected_before = tuner.rejections.copy() if tuner else None
    probe_before = tuner.probe_seconds if tuner else 0.0
    hardware_before = tuner.native_kernel_calls if tuner else 0
    disk_before = (tuner.disk_cache.hits, tuner.disk_cache.saved) if tuner else (0, 0)
    if tuner:
        tuner.probe_budget_start = probe_before
        tuner.session_prior_plans = {key for key, plan in tuner.plans.items()
                                     if plan is not None or key in tuner.native_measured}
        tuner.disk_checked.clear()
        tuner.disk_cache.begin_session()
        tuner.session_ram_hits.clear()
        tuner.session_probe_layouts.clear()
    try:
        yield
    finally:
        _ACTIVE.reset(token)
        if tuner:
            try:
                counts = tuple(a - b for a, b in zip(
                    (tuner.calls, tuner.native_calls, tuner.probes, tuner.validations, tuner.graph_skips), before))
                if summary is not None:
                    message = f"GEMM: {counts[0]} tuned, {counts[1]} native, {counts[2]} probes"
                    hits, saved = (tuner.disk_cache.hits - disk_before[0], tuner.disk_cache.saved - disk_before[1])
                    ram = len(tuner.session_ram_hits)
                    if hits or saved or ram:
                        message += f" ({hits} disk hits, {ram} RAM plans reused, {saved} saved)"
                    if counts[2]:
                        message += f"; probe {tuner.probe_seconds - probe_before:.3f}s"
                    summary.append(message)
                log.debug("[GPU Optimizer] GEMM: %d tuned calls, %d native calls, %d probes, %d layer checks, %d native allocation graph skips", *counts)
                if tuner.hardware_fast:
                    log.debug("[GPU Optimizer] GEMM native accelerated backend calls: %d", tuner.native_kernel_calls - hardware_before)
                if counts[2]:
                    log.debug("[GPU Optimizer] GEMM tuning wall time: %.3f s; layouts (format:MxNxK): %s",
                              tuner.probe_seconds - probe_before, ", ".join(tuner.session_probe_layouts))
                rejected = tuner.rejections - rejected_before
                if rejected:
                    log.debug("[GPU Optimizer] GEMM native reasons: %s", " | ".join(
                        f"{reason}={count}" for reason, count in rejected.most_common()))
                    for reason in rejected:
                        if reason in tuner.examples:
                            log.debug("[GPU Optimizer] GEMM native example (%s): %s", reason, tuner.examples[reason])
            finally:
                tuner.lock.release()


def setup(model, device):
    try:
        from comfy import ops, model_prefetch
        from comfy_kitchen import registry
        root = model.get_model_object("diffusion_model")
    except (ImportError, OSError, AttributeError, KeyError, TypeError):
        return None, "gemm=API unavailable"
    patches = getattr(model, "object_patches", None)
    add = getattr(model, "add_object_patch", None)
    if not isinstance(patches, dict) or not callable(add):
        return None, "gemm=object patch API unavailable"
    quant_type, mixed = getattr(ops, "QuantizedTensor", None), getattr(ops, "MixedPrecisionOp", None)
    if not isinstance(quant_type, type) or not isinstance(mixed, type) or not isinstance(root, torch.nn.Module):
        return None, "gemm=unsupported Linear API"
    tuner = GemmTuner(device, quant_type, registry, model_prefetch, getattr(model, "patches_uuid", None))
    if tuner.owner is None:
        return None, "gemm=patcher ownership unavailable"
    targets = []
    # _forward receives the native prepared weight; leave casts, LoRA and fused input-act paths alone.
    for path, module in root.named_modules():
        if not path:
            continue
        kind = "prepared"
        original = getattr(type(module), "_forward", None)
        method = "_forward"
        if not isinstance(module, mixed):
            kind = "cast"
            method = "forward_comfy_cast_weights"
            original = getattr(type(module), method, None)
            # Only the standard Comfy Linear cast implementation is reproduced.
            # FP8/cublas overrides and third-party forward implementations stay native.
            plain = getattr(getattr(ops, "disable_weight_init", None), "Linear", None)
            if (not isinstance(plain, type) or not isinstance(module, plain)
                    or getattr(type(module), "forward", None) is not plain.forward
                    or getattr(getattr(module, "forward", None), "__func__", None) is not plain.forward
                    or not _source_matches(original, _NATIVE_CAST, "comfy.ops")
                    or original.__globals__.get("CastBiasWeightContext") is not getattr(ops, "CastBiasWeightContext", None)
                    or not callable(getattr(ops, "CastBiasWeightContext", None))):
                continue
        elif not _source_matches(original, _NATIVE, "comfy.ops"):
            continue
        if original.__globals__.get("torch") is not torch:
            continue
        prefix = "diffusion_model." + path
        name = prefix + "." + method
        if any(p == prefix or p.startswith(prefix + ".") or prefix.startswith(p + ".") for p in patches):
            continue
        try:
            current = model.get_model_object(name)
        except (AttributeError, KeyError, TypeError):
            continue
        if getattr(current, "__func__", None) is original and getattr(current, "__self__", None) is module:
            targets.append((name, module, original, kind))
    if not targets:
        return None, "gemm=no compatible prepared Linear targets"

    def wrap(path, original):
        @functools.wraps(original)
        def forward(module, input, weight, bias):
            native = original.__get__(module, type(module))
            if _ACTIVE.get() is not tuner:
                return native(input, weight, bias)
            return tuner(path, module, native, input, weight, bias)
        setattr(forward, _MARK, True)
        return forward

    def wrap_cast(path, original):
        @functools.wraps(original)
        def forward(module, input):
            native = original.__get__(module, type(module))
            if (_ACTIVE.get() is not tuner or torch.is_grad_enabled() or _compiling()
                    or _has_forward_hooks(module) or getattr(module, "comfy_force_forward", False)):
                return native(input)
            # Keep the native cast context alive through the selected GEMM.
            with ops.CastBiasWeightContext(module, input, offloadable=True) as (weight, bias):
                return tuner(path, module, torch.nn.functional.linear, input, weight, bias)
        setattr(forward, _MARK, True)
        return forward

    installed = []
    try:
        for name, module, original, kind in targets:
            installed.append(name)
            adapter = wrap_cast if kind == "cast" else wrap
            add(name, types.MethodType(adapter(name, original), module))
    except BaseException:
        for name in installed:
            if owned(patches.get(name)):
                patches.pop(name)
        raise
    return tuner, f"gemm=experimental ({len(targets)} prepared Linear targets)"
