# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, Callable, Iterator, TypeVar

import torch

if __package__:
    from .autotune_cache import PlanCache, function_id
    from . import gpu_runtime as runtime
    from . import sparse_attention, quantized_gemm, memory_scheduler, residual_reuse
    from .fusion import _FUSION_MARK, _fusion_setup, _owned_fusion, _transformer
    from .fusion.kernels import _candidate_error, _capability, _capturing, _compiling, _fatal_cuda_error, _installed
else:
    from autotune_cache import PlanCache, function_id
    import gpu_runtime as runtime
    import sparse_attention
    import quantized_gemm
    import memory_scheduler
    import residual_reuse
    from fusion import _FUSION_MARK, _fusion_setup, _owned_fusion, _transformer
    from fusion.kernels import _candidate_error, _capability, _capturing, _compiling, _fatal_cuda_error, _installed


log = logging.getLogger("GPUOptimizer")
_TAG = "solricks.gpu_optimizer"
_OVERRIDE = "optimized_attention_override"
_COMPILE = "torch.compile"
_COMPILE_OPTIONS = "torch_compile_kwargs"
_COMPILE_OWNER = _TAG + ".compiler"
_MIB = 1024 ** 2
_T = TypeVar("_T")

# Attention probes: memory budget, cache size and timing threshold.
_MAX_PROBE_BYTES = 96 * _MIB
_PROBE_VRAM_DIVISOR = 128
_MIN_PROBE_FREE = 768 * _MIB
_MAX_ATTENTION_PROBES = 4
_MAX_ATTENTION_CACHE = 128
_PROBE_SPEED_RATIO = 0.90
_OOM_RETRY_SECONDS = 5.0

_KERNELS = {
    "Adaptive dense": ("pytorch", "flash"),
    "Preserve": (),
    "PyTorch SDPA": ("pytorch",),
    "FlashAttention": ("flash",),
    "SageAttention (INT8)": ("sage",),
    sparse_attention.MODE: ("sparse_flex25", "sparse_flex50", "sparse"),
}
_ATTENTION = tuple(_KERNELS)
_PROBED_MODES = ("Adaptive dense", sparse_attention.MODE)
_COMPILERS = ("Off", "Inductor blocks", "Inductor model")
_DENSE = {"attention_basic", "attention_pytorch", "attention_flash",
          "attention_split", "attention_sub_quad", "attention_xformers"}
_EXPLICIT = _DENSE | {"attention_sage", "attention3_sage"}
_TOLERANCE = {torch.float16: (0.002, 0.005, 0.0015),
              torch.bfloat16: (0.008, 0.02, 0.005)}
_BLOCKS = ("transformer_blocks", "single_transformer_blocks", "double_blocks",
           "single_blocks", "blocks", "layers", "video_blocks", "audio_blocks")


def _native_function(fn: Callable[..., Any]) -> Callable[..., Any]:
    return getattr(fn, "__wrapped__", fn)


def _same_function(a: Callable[..., Any], b: Callable[..., Any]) -> bool:
    return _native_function(a) is _native_function(b)


def _eligible(core: Any, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
              heads: int, mask: torch.Tensor | None, precision: torch.dtype | None,
              reshape: bool, kwargs: dict[str, Any], device: torch.device) -> bool:
    """Reject attention layouts and options not validated by the candidate kernels."""
    if not all(isinstance(t, torch.Tensor) for t in (q, k, v)):
        return False
    if q.device != device or q.dtype not in (torch.float16, torch.bfloat16):
        return False
    if any(t.device != q.device or t.dtype != q.dtype for t in (k, v)):
        return False
    # Unsupported options must keep their original attention semantics.
    if mask is not None or kwargs.get("enable_gqa", False) or not kwargs.get("low_precision_attention", True):
        return False
    if set(kwargs) - {"transformer_options", "_inside_attn_wrapper", "enable_gqa", "low_precision_attention", "scale"}:
        return False
    if precision not in (None, q.dtype):
        return False
    get_precision = getattr(core, "get_attn_precision", None)
    if not callable(get_precision) or get_precision(precision, q.dtype) not in (None, q.dtype):
        return False
    if "scale" in kwargs:
        scale = kwargs["scale"]
        if not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
            return False
    # Layout checks apply to both flattened and pre-reshaped QKV tensors.
    if not isinstance(heads, int) or heads < 1:
        return False
    if any(t.ndim != (4 if reshape else 3) or t.numel() == 0 for t in (q, k, v)):
        return False
    if k.shape != v.shape or q.shape[0] != k.shape[0]:
        return False
    if reshape:
        return q.shape[1] == k.shape[1] == heads and q.shape[-1] == k.shape[-1]
    return q.shape[-1] == k.shape[-1] and q.shape[-1] % heads == 0


def _signature(original: Callable[..., Any], q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
               heads: int, reshape: bool, output_reshape: bool, scale: float | None) -> tuple[Any, ...]:
    return (original, q.dtype, tuple((tuple(t.shape), tuple(t.stride())) for t in (q, k, v)),
            heads, reshape, output_reshape, scale)


def _timed(fn: Callable[[], _T], device: torch.device) -> tuple[_T, float]:
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
        result = fn()
        end.record(stream)
        end.synchronize()
        return result, start.elapsed_time(end)


def _equivalent(a: Any, b: Any) -> bool:
    """Check shape, dtype, device, finite values and both pointwise and RMS error."""
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        return False
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    tolerance = _TOLERANCE.get(a.dtype)
    if tolerance is None or not a.numel():
        return False
    atol, rtol, rms_limit = tolerance
    ref, candidate = a.float(), b.float()
    if not bool(torch.isfinite(ref).all() and torch.isfinite(candidate).all()):
        return False
    if not torch.allclose(candidate, ref, rtol=rtol, atol=atol):
        return False
    error = torch.linalg.vector_norm(candidate - ref)
    norm = torch.linalg.vector_norm(ref).clamp_min(0.01 * math.sqrt(ref.numel()))
    return bool(error <= norm * rms_limit)


class _Attention:
    """Select a compatible attention kernel without replacing external overrides."""
    def __init__(self, core: Any, mode: str, device: torch.device,
                 kernels: dict[str, Callable[..., Any] | None]) -> None:
        self.core = core
        self.mode = mode
        self.device = device
        self.kernels = kernels
        self.capability = _capability(device)
        self.cache: dict[tuple[Any, ...], Callable[..., Any] | None] = {}
        self.disk_cache = PlanCache(device, "attention")
        self.retry_after: dict[tuple[Any, ...], float] = {}
        self.lock = threading.Lock()
        self.probes = 0
        self.probe_bytes = None

    def __deepcopy__(self, memo: dict[int, Any]) -> _Attention:
        existing = memo.get(id(self))
        if existing is not None:
            return existing
        other = object.__new__(type(self))
        memo[id(self)] = other
        other.__dict__ = {**self.__dict__, "kernels": self.kernels.copy(),
                          "cache": {}, "retry_after": {}, "lock": threading.Lock(), "probes": 0,
                          "disk_cache": PlanCache(self.device, "attention")}
        return other

    def _candidates(self, original: Callable[..., Any], q: torch.Tensor, heads: int,
                    reshape: bool) -> Iterator[tuple[str, Callable[..., Any]]]:
        dim = q.shape[-1] if reshape else q.shape[-1] // heads
        for name in _KERNELS[self.mode]:
            fn = self.kernels.get(name)
            if not callable(fn) or _same_function(fn, original):
                continue
            if name == "flash" and (self.capability < (8, 0) or dim % 8 or not 0 < dim <= 256):
                continue
            if name == "sage" and (self.capability < (8, 0) or dim not in (64, 128)):
                continue
            yield name, fn

    def _probe_limit(self) -> int:
        # CPU-based tests and non-CUDA devices must never query CUDA properties.
        if self.device.type != "cuda":
            return _MAX_PROBE_BYTES
        if self.probe_bytes is not None:
            return self.probe_bytes
        if not torch.cuda.is_available():
            return _MAX_PROBE_BYTES
        try:
            total = torch.cuda.get_device_properties(self.device).total_memory
        except (AssertionError, RuntimeError, ValueError) as error:
            if _fatal_cuda_error(error):
                raise
            # Do not freeze a conservative fallback after a temporary query failure.
            return _MAX_PROBE_BYTES
        if total <= 0:
            return _MAX_PROBE_BYTES
        # Scale with the selected device, not a GPU model or fixed upper ceiling.
        # _probe_allowed still requires live free-memory headroom before probing.
        self.probe_bytes = max(_MAX_PROBE_BYTES, total // _PROBE_VRAM_DIVISOR)
        return self.probe_bytes

    def _probe_allowed(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
        if _compiling():
            return False
        if _capturing(self.device):
            return False
        size = sum(t.numel() * t.element_size() for t in (q, k, v))
        if size > self._probe_limit():
            return False
        free, _ = torch.cuda.mem_get_info(self.device)
        return free >= max(_MIN_PROBE_FREE, 8 * size)

    def _remember_native(self, key: tuple[Any, ...]) -> None:
        if key in self.cache or len(self.cache) < _MAX_ATTENTION_CACHE:
            self.cache[key] = None

    def __call__(self, original: Callable[..., Any], q: torch.Tensor, k: torch.Tensor,
                 v: torch.Tensor, heads: int, mask: torch.Tensor | None = None,
                 attn_precision: torch.dtype | None = None, skip_reshape: bool = False,
                 skip_output_reshape: bool = False, **kwargs: Any) -> Any:
        args = (q, k, v, heads)
        opts = dict(kwargs, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape,
                    skip_output_reshape=skip_output_reshape, _inside_attn_wrapper=True)

        def run(fn: Callable[..., Any]) -> Any:
            return fn(*args, **opts)

        allowed = _DENSE if self.mode in _PROBED_MODES else _EXPLICIT
        if (getattr(original, "__module__", None) != self.core.__name__
                or getattr(original, "__name__", None) not in allowed
                or not _eligible(self.core, q, k, v, heads, mask, attn_precision,
                                 skip_reshape, kwargs, self.device)):
            return run(original)

        if self.mode == sparse_attention.MODE:
            if (_compiling() or _capturing(self.device)
                    or not sparse_attention.supported(q, k, v, heads, skip_reshape)):
                return run(original)

        b, d = q.shape[0], q.shape[-1] if skip_reshape else q.shape[-1] // heads
        length = q.shape[2] if skip_reshape else q.shape[1]
        expected = (b, heads, length, d) if skip_output_reshape else (b, length, heads * d)
        if _compiling():
            if self.mode in _PROBED_MODES:
                return run(original)
            candidate = next(self._candidates(original, q, heads, skip_reshape), None)
            return run(candidate[1] if candidate else original)
        key = _signature(original, q, k, v, heads, skip_reshape,
                         skip_output_reshape, kwargs.get("scale"))
        if self.mode not in _PROBED_MODES:
            with self.lock:
                retry = self.retry_after.get(key)
                use_native = key in self.cache or (retry is not None and retry > time.monotonic())
            if use_native:
                return run(original)
            candidate = next(self._candidates(original, q, heads, skip_reshape), None)
            if candidate is None:
                return run(original)
            return self._dispatch(run, original, candidate[1], q, expected, key)

        cached, selected, candidates = self._reserve_probe(key, original, q, k, v, heads, skip_reshape)
        if cached:
            return self._dispatch(run, original, selected, q, expected, key) if selected else run(original)
        if not candidates:
            return run(original)

        return self._run_probe(run, original, q, key, candidates)

    def _reserve_probe(self, key: tuple[Any, ...], original: Callable[..., Any],
                       q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int,
                       skip_reshape: bool) -> tuple[bool, Callable[..., Any] | None, tuple[tuple[str, Callable[..., Any]], ...]]:
        """Reserve one probe per signature; concurrent calls use native attention."""
        with self.lock:
            cached = key in self.cache
            selected = self.cache.get(key)
            candidates = ()
            if not cached and self.probes < _MAX_ATTENTION_PROBES:
                size = sum(t.numel() * t.element_size() for t in (q, k, v))
                if size > self._probe_limit():
                    self._remember_native(key)
                    log.debug("[GPU Optimizer] Attention probe skipped: %.1f MiB QKV", size / _MIB)
                else:
                    candidates = tuple(self._candidates(original, q, heads, skip_reshape))
                    if not candidates:
                        self._remember_native(key)
                    elif self._probe_allowed(q, k, v):
                        self.probes += 1
                        # Reserve the slot before releasing the lock; no duplicate GPU probe.
                        self.cache[key] = None
                    else:
                        candidates = ()
        return cached, selected, candidates

    def _run_probe(self, run: Callable[..., Any], original: Callable[..., Any], q: torch.Tensor,
                   key: tuple[Any, ...], candidates: tuple[tuple[str, Callable[..., Any]], ...]) -> Any:
        reference = run(original)
        # Sparse attention stays on its existing content-dependent probe path.
        # A dense disk hit must still satisfy the current numerical tolerance.
        disk_key = None
        if self.mode == "Adaptive dense" and self.disk_cache.available():
            source = function_id(original)
            candidate_ids = tuple((name, function_id(fn)) for name, fn in candidates)
            if source is not None and all(identity is not None for _, identity in candidate_ids):
                disk_key = (self.mode, source, key[1:], candidate_ids,
                            quantized_gemm._precision_policy(),
                            tuple((name, getattr(torch.backends.cuda, name, lambda: None)())
                                  for name in ("flash_sdp_enabled", "mem_efficient_sdp_enabled",
                                               "math_sdp_enabled", "cudnn_sdp_enabled")))
                label = self.disk_cache.lookup(disk_key, tuple(name for name, _ in candidates))
                if label is not None:
                    candidate = next(fn for name, fn in candidates if name == label)
                    try:
                        output = run(candidate)
                        valid = _equivalent(reference, output)
                        del output
                    except (RuntimeError, NotImplementedError) as error:
                        if not _candidate_error(error):
                            raise
                        log.debug("[GPU Optimizer] Attention cached plan unavailable: %s", error)
                        return reference
                    if valid:
                        with self.lock:
                            self.cache[key] = candidate
                        self.disk_cache.accepted()
                        log.debug("[GPU Optimizer] Attention cached plan validated: %s", label)
                        return reference
                    self.disk_cache.discard(disk_key)
        # The reference call also warms the native kernel; keep two timed samples.
        try:
            selected, base_ms, best_ms, label = self._benchmark(run, original, reference, candidates)
        except torch.cuda.OutOfMemoryError as error:
            if _fatal_cuda_error(error):
                raise
            log.info("[GPU Optimizer] Attention probe ran out of VRAM")
        else:
            with self.lock:
                self.cache[key] = selected
            if selected is not None and disk_key is not None:
                self.disk_cache.record(disk_key, label)
            log.debug("[GPU Optimizer] Attention %s: %.3f -> %.3f ms (%s)",
                     tuple(q.shape), base_ms, best_ms, label)
            if self.mode == sparse_attention.MODE:
                log.debug("[GPU Optimizer] Sparse experimental: %s",
                         "selected (approximate output; sample checks active)" if selected else "native retained")
        return reference

    def _dispatch(self, run: Callable[..., Any], original: Callable[..., Any],
                  candidate: Callable[..., Any], q: torch.Tensor, expected: tuple[int, ...],
                  key: tuple[Any, ...] | None = None) -> Any:
        if _capturing(self.device):
            return run(original)
        transient = False
        try:
            output = run(candidate)
            if (isinstance(output, torch.Tensor) and output.shape == expected
                    and output.dtype == q.dtype and output.device == q.device):
                if self.mode == sparse_attention.MODE and key is not None:
                    divisor = sparse_attention.divisor_for(candidate)
                    if divisor is not None:
                        sparse_attention.record(q, key[3], key[4], divisor)
                return output
            del output
            log.warning("[GPU Optimizer] Attention output mismatch; using existing kernel")
        except (RuntimeError, NotImplementedError) as error:
            if not _candidate_error(error):
                raise
            log.info("[GPU Optimizer] Attention fallback: %s", error)
            transient = isinstance(error, torch.cuda.OutOfMemoryError)
        if key is not None:
            with self.lock:
                if transient and self.mode not in _PROBED_MODES:
                    if key in self.retry_after or len(self.retry_after) < _MAX_ATTENTION_CACHE:
                        self.retry_after[key] = time.monotonic() + _OOM_RETRY_SECONDS
                else:
                    self._remember_native(key)
        return run(original)

    def _benchmark(self, run: Callable[..., Any], original: Callable[..., Any], reference: torch.Tensor,
                   candidates: tuple[tuple[str, Callable[..., Any]], ...]) -> tuple[Callable[..., Any] | None, float, float, str]:
        def measure(fn: Callable[..., Any]) -> tuple[Any, float]:
            return _timed(lambda: run(fn), self.device)

        baseline = []
        for _ in range(2):
            output, elapsed = measure(original)
            del output
            baseline.append(elapsed)
        base_ms = best_ms = min(baseline)
        if any(not math.isfinite(ms) or ms <= 0 for ms in baseline):
            return None, base_ms, base_ms, "existing"
        best, label = None, "existing"
        for name, fn in candidates:
            try:
                if name.startswith("sparse"):
                    timings = self._probe_candidate(run, measure, fn, reference, sparse_attention._close)
                else:
                    timings = self._probe_candidate(run, measure, fn, reference)
            except (RuntimeError, NotImplementedError) as error:
                if not _candidate_error(error):
                    raise
                log.info("[GPU Optimizer] %s probe skipped: %s", name, error)
                continue
            if (timings and all(math.isfinite(ms) and ms > 0 for ms in timings)
                    and max(timings) < best_ms * _PROBE_SPEED_RATIO):
                best, best_ms, label = fn, max(timings), name
        return best, base_ms, best_ms, label

    @staticmethod
    def _probe_candidate(run: Callable[..., Any], measure: Callable[..., tuple[Any, float]],
                         fn: Callable[..., Any], reference: torch.Tensor,
                         validate: Callable[..., bool] | None = None) -> list[float] | None:
        validate = _equivalent if validate is None else validate
        output = run(fn)
        valid = validate(reference, output)
        del output
        if not valid:
            return None
        timings = []
        for _ in range(2):
            output, elapsed = measure(fn)
            valid = validate(reference, output)
            del output
            if not valid:
                return None
            timings.append(elapsed)
        return timings


def _attention_setup(model: Any, mode: str, device: torch.device) -> str:
    if mode == "Preserve":
        return "attention=existing"
    options = _transformer(model)
    if _OVERRIDE in options:
        return "attention=existing model override"
    try:
        from comfy.ldm.modules import attention as core
    except (ImportError, OSError):
        return "attention=API unavailable"
    get = getattr(core, "get_attention_function", None)
    if not callable(get):
        return "attention=API unavailable"
    layer_type = getattr(core, "ComfyAttention", None)
    modules = getattr(model.model, "modules", None)
    if isinstance(layer_type, type) and callable(modules):
        if any(isinstance(m, layer_type) and getattr(m, "function", None) is not None for m in modules()):
            return "attention=existing layer configuration"
    kernels = {name: get(name, None) for name in ("pytorch", "flash", "sage")}
    if mode == sparse_attention.MODE:
        kernels["sparse"] = sparse_attention.attention
        if sparse_attention.flex_available() and _capability(device) >= (8, 0):
            kernels["sparse_flex25"] = sparse_attention.flex_quarter
            kernels["sparse_flex50"] = sparse_attention.flex_half
    requested = None if mode in _PROBED_MODES else _KERNELS[mode][0]
    if requested and not callable(kernels[requested]):
        return f"attention={mode} unavailable"
    if requested in ("flash", "sage") and _capability(device) < (8, 0):
        return f"attention={mode} unavailable on this GPU"
    if not any(callable(fn) for fn in kernels.values()):
        return "attention=no registered kernel"
    options[_OVERRIDE] = _Attention(core, mode, device, kernels)
    return f"attention={mode}"


def _compile_targets(model: Any, mode: str) -> list[str]:
    if mode == "Inductor model":
        return ["diffusion_model"]
    root = model.get_model_object("diffusion_model")
    keys, seen = [], set()
    for name in _BLOCKS:
        group = getattr(root, name, None)
        if not isinstance(group, torch.nn.ModuleList):
            continue
        for index, block in enumerate(group):
            if id(block) not in seen:
                keys.append(f"diffusion_model.{name}.{index}")
                seen.add(id(block))
    return keys


def _compile_setup(model: Any, mode: str, apply_kind: Any) -> str:
    if mode == "Off":
        return "compile=off"
    dynamic = getattr(model, "is_dynamic", None)
    if not callable(dynamic) or dynamic():
        return "compile=skipped; dynamic VRAM retained"
    if model.get_wrappers(apply_kind, _COMPILE) or _COMPILE_OPTIONS in model.model_options:
        return "compile=existing"
    if not callable(getattr(torch, "compile", None)) or not _installed("triton"):
        return "compile=Torch/Triton unavailable"
    try:
        from comfy_api.torch_helpers import set_torch_compile_wrapper
        from torch._inductor import list_options
    except (ImportError, OSError):
        return "compile=API unavailable"
    try:
        if "triton.cudagraphs" not in list_options():
            return "compile=unsupported Inductor options"
        keys = _compile_targets(model, mode)
    except (ImportError, OSError, RuntimeError, TypeError, AttributeError, ValueError) as error:
        log.info("[GPU Optimizer] Compiler discovery: %s", error)
        return "compile=unavailable"
    if not keys:
        return "compile=no recognized blocks"
    try:
        set_torch_compile_wrapper(model=model, backend="inductor", keys=keys, fullgraph=False,
                                  dynamic=None, options={"triton.cudagraphs": False})
        wrappers = model.get_wrappers(apply_kind, _COMPILE)
        if len(wrappers) != 1:
            raise RuntimeError("unexpected compiler wrapper layout")
    except (ImportError, OSError, RuntimeError, TypeError, AttributeError, ValueError) as error:
        model.remove_wrappers_with_key(apply_kind, _COMPILE)
        model.model_options.pop(_COMPILE_OPTIONS, None)
        log.warning("[GPU Optimizer] Compiler setup: %s", error)
        return "compile=setup failed"
    native = wrappers[0]

    def compiled(executor: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        try:
            return native(executor, *args, **kwargs)
        except Exception as error:
            if type(error).__module__.startswith(("torch._dynamo", "torch._inductor", "triton")):
                log.error("[GPU Optimizer] Compiler failed at runtime; set compile_mode=Off: %s", error)
            raise

    model.remove_wrappers_with_key(apply_kind, _COMPILE)
    model.add_wrapper_with_key(apply_kind, _COMPILE, compiled)
    model.model_options[_COMPILE_OWNER] = compiled
    return f"compile={mode}, {len(keys)} target(s)"


def _clear_owned(model: Any, sampler_kind: Any, apply_kind: Any) -> None:
    model.remove_wrappers_with_key(sampler_kind, _TAG)
    memory_scheduler.clear(model)
    residual_reuse.clear(model)
    patches = getattr(model, "object_patches", {})
    for name, value in list(patches.items()):
        if _owned_fusion(value) or quantized_gemm.owned(value) or residual_reuse.owned(value):
            del patches[name]
    options = _transformer(model)
    options.pop(_FUSION_MARK, None)
    if isinstance(options.get(_OVERRIDE), _Attention):
        options.pop(_OVERRIDE)
    owner = model.model_options.pop(_COMPILE_OWNER, None)
    wrappers = model.get_wrappers(apply_kind, _COMPILE)
    if owner is not None and any(wrapper is owner for wrapper in wrappers):
        remaining = [wrapper for wrapper in wrappers if wrapper is not owner]
        model.remove_wrappers_with_key(apply_kind, _COMPILE)
        for wrapper in remaining:
            model.add_wrapper_with_key(apply_kind, _COMPILE, wrapper)
        if not remaining:
            model.model_options.pop(_COMPILE_OPTIONS, None)


def _configure_compute(cloned: Any, cfg: runtime._Settings, device: torch.device, attention_backend: str,
                       compile_mode: str, apply_kind: Any) -> tuple[Any, str, str, str]:
    """Configure only the compute paths that the cloned patcher can safely use."""
    fusion, fusion_status = None, "fusion=off"
    attention_status, compile_status = "attention=existing", "compile=off"

    if runtime._is_hip():
        if cfg.mode == "Optimize":
            fusion_status = "fusion=skipped; ROCm"
        attention_status = "attention=existing; ROCm"
        if compile_mode != "Off":
            compile_status = "compile=skipped; ROCm"
        if cfg.telemetry:
            log.info("[GPU Optimizer] NVML settings ignored on ROCm")

    elif cfg.mode == "Optimize":
        compile_status = _compile_setup(cloned, compile_mode, apply_kind) if compile_mode != "Off" else "compile=off"
        compiled = (_COMPILE_OPTIONS in cloned.model_options
                    or bool(cloned.get_wrappers(apply_kind, _COMPILE)))

        if compiled and attention_backend in _PROBED_MODES:
            attention_status = "attention=existing; adaptive probing disabled during compilation"
        else:
            attention_status = _attention_setup(cloned, attention_backend, device)

        if compiled:
            fusion_status = "fusion=skipped; compile active"
        else:
            fusion, fusion_status = _fusion_setup(cloned, device)

    return fusion, attention_status, compile_status, fusion_status


def _setup_fast_gemm(model, device, enabled):
    if not enabled:
        return None, "gemm=off"
    tuner, status = quantized_gemm.setup(model, device)
    if isinstance(tuner, quantized_gemm.GemmTuner):
        tuner.hardware_fast = True
        status = status.replace("experimental", "native quantized kernel tuning")
    return tuner, status
