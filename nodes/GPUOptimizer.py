# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

from __future__ import annotations

import logging
from typing import Any

if __package__:
    from .gpu_optimizer import gpu_runtime as runtime, gpu_compute as compute
    from .gpu_optimizer import sparse_attention, quantized_gemm, memory_scheduler, residual_reuse, h3_reuse
else:
    from gpu_optimizer import gpu_runtime as runtime
    from gpu_optimizer import gpu_compute as compute
    from gpu_optimizer import sparse_attention
    from gpu_optimizer import quantized_gemm
    from gpu_optimizer import memory_scheduler
    from gpu_optimizer import residual_reuse
    from gpu_optimizer import h3_reuse


__version__ = "0.6.0"
log = logging.getLogger("GPUOptimizer")
_MODES = ("Optimize", "Monitor", residual_reuse.MODE)


class GPUOptimizer:
    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, tuple[Any, ...]]]:
        return {"required": {
            "model": ("MODEL",),
            "mode": (list(_MODES), {"default": residual_reuse.MODE,
                "tooltip": "Optimize retains normal computation. Monitor reports diagnostics. Fast: Reduces redundant transformer computation through adaptive reuse. H3/Lumina reuse is approximate and may change output quality."}),
            "preview": (list(runtime._PREVIEWS), {"default": "Disabled", "tooltip": "Live preview frequency."}),
        }, "optional": {
            "power_headroom_percent": ("INT", {"default": 0,
                "tooltip": "Legacy workflow setting; ignored. Board power is unchanged."}),
            "precise_timing": ("BOOLEAN", {"default": False,
                "tooltip": "Synchronize GPU work at sampler boundaries."}),
            "attention_backend": (list(compute._ATTENTION), {"default": "Preserve",
                "tooltip": "Dense benchmark with FP16/BF16 tolerances. Explicit SDPA/Flash/Sage skip probes; Sage INT8 may change output quality. Sparse: Reduces attention computation through adaptive block selection."}),
            "compile_mode": (list(compute._COMPILERS), {"default": "Off",
                "tooltip": "Compile static model patchers with Inductor."}),
            "collect_telemetry": ("BOOLEAN", {"default": False,
                "tooltip": "Collect GPU telemetry in Optimize; always enabled in Monitor."}),
            "power_temperature_limit_c": ("INT", {"default": runtime._POWER_TEMP_LIMIT,
                "tooltip": "Legacy workflow setting; ignored."}),
            "dry_run": ("BOOLEAN", {"default": False,
                "tooltip": "Report device and requested settings without patching the model."}),
            "runtime_profile": ("BOOLEAN", {"default": False,
                "tooltip": "Profile GPU execution. H3 uses CUDA phase events; other models use torch profiler. Disable for timing comparisons."}),
            "gemm_optimization": ("BOOLEAN", {"default": False,
                "tooltip": "Experimental INT8, INT4, FP8 and floating-point prepared Linear tuning. Exact probe outputs required; native fallback. FP8 hardware support required for native FP8 tuning."}),
            "memory_scheduling": ("BOOLEAN", {"default": True,
                "tooltip": "Experimental pressure-aware admission for existing dynamic prefetch. Retains native offload and disables prefetch only under low estimated headroom."}),
        }}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "status")
    FUNCTION = "execute"
    CATEGORY = "SOLRICKS/Optimization"
    DESCRIPTION = "Automatic model-specific kernel fusion, GPU kernel selection and sampler monitoring."

    def execute(self, model: Any, **kwargs: Any) -> dict[str, Any]:
        result = self.patch(model, **kwargs)
        return {"ui": {"gpu_optimizer_model": [runtime._model_label(result[0])],
                       "gpu_optimizer_status": [result[1]]},
                "result": result}

    def patch(self, model: Any, mode: str = residual_reuse.MODE, preview: str = "Disabled",
              power_headroom_percent: Any = 0, precise_timing: bool = False,
              attention_backend: str = "Preserve", compile_mode: str = "Off",
              collect_telemetry: bool = False, power_temperature_limit_c: Any = runtime._POWER_TEMP_LIMIT,
              dry_run: bool = False, runtime_profile: bool = False,
              gemm_optimization: bool = False, memory_scheduling: bool = True) -> tuple[Any, str]:
        """Clone and configure a supported patcher without changing weights or board power."""
        if mode not in _MODES or preview not in runtime._PREVIEWS:
            raise ValueError("Invalid GPU Optimizer mode or preview policy")
        if attention_backend not in compute._ATTENTION or compile_mode not in compute._COMPILERS:
            raise ValueError("Invalid GPU Optimizer compute mode")
        # Keep the old widget slots for saved workflows, but never use their values.
        if (type(power_headroom_percent) is not int or power_headroom_percent != 0
                or type(power_temperature_limit_c) is not int
                or power_temperature_limit_c != runtime._POWER_TEMP_LIMIT):
            log.info("[GPU Optimizer] Legacy power settings ignored; board power unchanged")

        warning = runtime._warn_pending_power_recovery()
        notice = f" | WARNING: {warning}" if warning else ""

        if dry_run:
            device = runtime._device(model)
            hardware = runtime._info(device) if device is not None else "no CUDA/HIP device"
            status = (f"Dry run | {hardware} | mode={mode}; attention={attention_backend}; "
                      f"compile={compile_mode}; preview={preview}; multi-GPU={runtime._multi_gpu(model)}; "
                      f"telemetry={mode == 'Monitor' or bool(collect_telemetry)}; profile={bool(runtime_profile)}; "
                      f"gemm={bool(gemm_optimization)}; memory={bool(memory_scheduling)}; "
                      "board power unchanged; "
                      "model unchanged; kernels not tested")
            log.info("[GPU Optimizer %s] %s", __version__, status)
            return model, f"GPU Optimizer {__version__} | {status}{notice}"

        original = model
        try:
            try:
                from comfy.patcher_extension import WrappersMP
                sampler_kind, apply_kind = WrappersMP.SAMPLER_SAMPLE, WrappersMP.APPLY_MODEL
            except (ImportError, AttributeError):
                return model, "GPU Optimizer: ComfyUI wrapper API unavailable" + notice

            if not all(callable(getattr(model, name, None)) for name in (
                    "clone", "get_wrappers", "add_wrapper_with_key", "remove_wrappers_with_key")):
                return model, "GPU Optimizer: unsupported model patcher" + notice

            device = runtime._device(model)
            if device is None or runtime._multi_gpu(model):
                reason = "no CUDA/HIP device" if device is None else "multi-GPU model retained"
                owned = (model.get_wrappers(sampler_kind, compute._TAG)
                         or isinstance(compute._transformer(model, create=False).get(compute._OVERRIDE), compute._Attention)
                         or compute._COMPILE_OWNER in model.model_options
                         or any(compute._owned_fusion(v) or quantized_gemm.owned(v) or residual_reuse.owned(v)
                                for v in getattr(model, "object_patches", {}).values())
                         or any(isinstance(w, residual_reuse.ReusePolicy) for w in model.get_wrappers(
                             residual_reuse.KIND, residual_reuse.KEY))
                         or any(isinstance(w, memory_scheduler.MemoryPolicy) for w in model.get_wrappers(
                             memory_scheduler.KIND, memory_scheduler.KEY)))
                if owned:
                    model = model.clone()
                    compute._clear_owned(model, sampler_kind, apply_kind)
                return model, f"GPU Optimizer: {reason}{notice}"

            cloned = model.clone()
            compute._clear_owned(cloned, sampler_kind, apply_kind)

            compute_mode = "Optimize" if mode == residual_reuse.MODE else mode
            cfg = runtime._Settings(compute_mode, preview, mode == "Monitor" or bool(collect_telemetry),
                            bool(precise_timing), bool(runtime_profile),
                            compute_mode == "Optimize" and attention_backend == sparse_attention.MODE)

            fusion, attention_status, compile_status, fusion_status = compute._configure_compute(
                cloned, cfg, device, attention_backend, compile_mode, apply_kind)

            gemm = memory = None
            gemm_status, memory_status = "gemm=off", "memory=native"
            compiled = (compute._COMPILE_OPTIONS in cloned.model_options
                        or bool(cloned.get_wrappers(apply_kind, compute._COMPILE)))
            if cfg.mode == "Optimize" and not runtime._is_hip() and not compiled:
                if memory_scheduling:
                    memory, memory_status = memory_scheduler.setup(cloned, device)
            elif gemm_optimization or memory_scheduling:
                gemm_status, memory_status = "gemm=skipped", "memory=native; optimization unavailable"

            reuse = None
            reuse_status = "reuse=unavailable"
            if mode == residual_reuse.MODE and not runtime._is_hip() and not compiled:
                # Keep approximation modes separate during validation.
                if attention_backend == sparse_attention.MODE:
                    reuse_status = "reuse=disabled with sparse attention"
                else:
                    # H3 reuse patches the block loop, not attention.
                    reuse, h3_status = h3_reuse.setup(cloned, device)
                    if h3_status is not None:
                        reuse_status = h3_status
                    elif (compute._OVERRIDE in compute._transformer(cloned, create=False)
                          and not isinstance(compute._transformer(cloned, create=False)[compute._OVERRIDE], compute._Attention)):
                        reuse_status = "reuse=existing attention override retained"
                    elif attention_status == "attention=existing layer configuration":
                        reuse_status = "reuse=existing layer configuration retained"
                    else:
                        reuse, reuse_status = residual_reuse.setup(cloned, device)
            if gemm_optimization and cfg.mode == "Optimize" and not runtime._is_hip() and not compiled:
                if mode == residual_reuse.MODE:
                    gemm, gemm_status = compute._setup_fast_gemm(cloned, device, gemm_optimization)
                else:
                    gemm, gemm_status = quantized_gemm.setup(cloned, device)
            cloned.add_wrapper_with_key(sampler_kind, compute._TAG, runtime._Sampler(cfg, device, fusion, gemm, memory, reuse))
            status = f"{mode} | {runtime._info(device)} | {attention_status}; {compile_status}; {fusion_status}"
            if gemm_optimization or memory_scheduling:
                status += f"; {gemm_status}; {memory_status}"
            if mode == residual_reuse.MODE:
                status += f"; {reuse_status}"
            if runtime_profile:
                status += "; profiler=on"
            log.info("[GPU Optimizer %s] %s", __version__, status)
            return cloned, f"GPU Optimizer {__version__} | {status}{notice}"
        except Exception as error:
            if compute._fatal_cuda_error(error):
                raise
            # Optimization is optional: the native model must still load and sample.
            log.warning("[GPU Optimizer] Optimization skipped; using the native model: %s: %s",
                        type(error).__name__, error)
            return original, (f"GPU Optimizer {__version__} | native model; optimization skipped "
                              f"({type(error).__name__}: {error}){notice}")


NODE_CLASS_MAPPINGS = {"GPUOptimizer": GPUOptimizer}
NODE_DISPLAY_NAME_MAPPINGS = {"GPUOptimizer": "GPU Optimizer"}
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
