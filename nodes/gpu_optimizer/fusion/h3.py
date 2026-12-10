# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

"""H3 modulation fusion, adaptive dispatch and sampler statistics."""

import functools
import logging
import time
import types
import uuid
import weakref
from typing import NamedTuple

import torch

if __package__ and "." in __package__:
    from ..autotune_cache import PlanCache
else:
    from autotune_cache import PlanCache

from . import _FUSION_MARK, _has_forward_hooks, _source_matches, _source_tree, _transformer
from .kernels import (
    _capturing, _compiling, _fatal_cuda_error, _installed,
    _load_modulation_kernel, _load_h3_row_kernel, _load_h3_indexed_gate_kernel, _triton_probe_error,
)


log = logging.getLogger("GPUOptimizer")
_FUSION_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MIN_FUSION_ELEMENTS = 16384
_MIN_TUNE_ELEMENTS = 4 * 1024**2
_MAX_TUNED_LAYOUTS = 6
# Probe cost is paid once per layout, never on a steady-state kernel dispatch.
_TUNE_SPEED_RATIO = 0.95
_TUNE_BUDGET = 2.0


def _cuda_timed(fn, device):
    with torch.cuda.device(device):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)


def _bitwise_equal(a, b):
    bits = torch.int16 if a.dtype in (torch.float16, torch.bfloat16) else torch.int32
    return torch.equal(a.view(bits), b.view(bits))



class _H3Stats(NamedTuple):
    totals: tuple[int, int, int]
    indexed: int
    row_checks: int
    tiled: int
    gates: int
    maps: int
    tuning: float
    dispatch_start: int
    cache_hits: int = 0
    cache_saved: int = 0


class _H3Fusion:
    def __init__(self, native, kernel, device):
        self.native = native
        self.kernel = kernel
        self.device = device
        self.verified = {}
        self.row_cache = {}
        self.calls = self.elements = self.skipped = 0
        self.indexed_calls = self.inference_row_checks = 0
        self.disabled = False
        self.plans = {}
        self.disk_cache = PlanCache(device, "h3")
        self.gate_plans = {}
        self.tune_seconds = 0.0
        self.native_measured = False
        self.dispatch_reports = []
        self.row_kernel = None
        self.gate_kernel = None
        self.gate_native = None
        self.gate_calls = 0
        self.row_tiled_calls = 0
        self.profile_phases = True
        self.versioned_row_maps = 0

    def snapshot(self):
        return self.calls, self.elements, self.skipped

    def stats_snapshot(self) -> _H3Stats:
        return _H3Stats(self.snapshot(), self.indexed_calls, self.inference_row_checks,
                        self.row_tiled_calls, self.gate_calls, self.versioned_row_maps,
                        self.tune_seconds, len(self.dispatch_reports),
                        self.disk_cache.hits, self.disk_cache.saved)

    def log_stats(self, before: _H3Stats) -> str:
        calls, elements, skipped = (a - b for a, b in zip(self.snapshot(), before.totals))
        log.debug("[GPU Optimizer] H3 modulation: %d fused segments, %.1fM elements, %d native segments",
                 calls, elements / 1e6, skipped)
        log.debug("[GPU Optimizer] H3 row maps: %d indexed fused segments, %d inference validations",
                 self.indexed_calls - before.indexed, self.inference_row_checks - before.row_checks)
        log.debug("[GPU Optimizer] H3 adaptive kernels: %d row-tiled segments, %d indexed gated residuals, %d versioned row maps; tuning %.3f s",
                 self.row_tiled_calls - before.tiled, self.gate_calls - before.gates,
                 self.versioned_row_maps - before.maps, self.tune_seconds - before.tuning)
        dispatch = self.dispatch_reports[before.dispatch_start:]
        if dispatch:
            log.debug("[GPU Optimizer] H3 segment dispatch: %s", " | ".join(
                f"{shape} {dtype}: {native_ms:.3f} -> {chosen_ms:.3f} ms ({plan})"
                for shape, dtype, native_ms, chosen_ms, plan in dispatch))
        if self.disk_cache.hits or self.disk_cache.saved:
            log.debug("[GPU Optimizer] H3 cache: %d validated hits, %d saved (session totals)",
                      self.disk_cache.hits, self.disk_cache.saved)
        summary = (f"H3: {calls} fused, {self.row_tiled_calls - before.tiled} row-tiled, "
                   f"{skipped} native")
        hits, saved = self.disk_cache.hits - before.cache_hits, self.disk_cache.saved - before.cache_saved
        if hits or saved:
            summary += f" ({hits} disk hits, {saved} saved)"
        return summary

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
            return bool((lo >= -table_rows) & (hi < table_rows))
        key = (id(row), row._version, table_rows)
        previous = self.row_cache.get(key)
        if previous is not None and previous[0]() is row:
            return previous[1]
        lo, hi = torch.aminmax(row)
        valid = bool((lo >= -table_rows) & (hi < table_rows))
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

    def _row_launch(self, h, shift, scale, row, tile):
        indexed = isinstance(row, torch.Tensor)
        br, bc = tile
        if self.row_kernel is None:
            self.row_kernel = _load_h3_row_kernel()
        scalar = 0 if indexed else row % scale.shape[0]
        with torch.cuda.device(self.device):
            self.row_kernel[((h.shape[0] + br - 1) // br, (h.shape[1] + bc - 1) // bc)](
                h, shift, scale, row if indexed else h, h.shape[0], scalar, scale.shape[0],
                h.shape[1], shift.stride(0), scale.stride(0), indexed, br, bc,
                num_warps=4 if br * bc <= 2048 else 8, enable_fp_fusion=False)

    def _gate_launch(self, x, gate, other, row, tile):
        br, bc = tile
        if self.gate_kernel is None:
            self.gate_kernel = _load_h3_indexed_gate_kernel()
        with torch.cuda.device(self.device):
            self.gate_kernel[((x.shape[0] + br - 1) // br, (x.shape[1] + bc - 1) // bc)](
                x, other, gate, row, x.shape[0], gate.shape[0], x.shape[1], gate.stride(0),
                br, bc, num_warps=4 if br * bc <= 2048 else 8, enable_fp_fusion=False)

    def _tune_room(self, h, indexed):
        if self.device.type != "cuda" or h.numel() < _MIN_TUNE_ELEMENTS:
            return False
        if self.tune_seconds >= _TUNE_BUDGET or len(self.plans) + len(self.gate_plans) >= _MAX_TUNED_LAYOUTS:
            return False
        try:
            from comfy import model_prefetch
        except ImportError:
            model_prefetch = None
        if model_prefetch is not None:
            if getattr(model_prefetch, "malloc_graph_recording", lambda: False)():
                return False
        try:
            free, total = torch.cuda.mem_get_info(self.device)
            # Two probe copies and native intermediates; leave capacity for offload.
            needed = h.numel() * h.element_size() * (6 if indexed else 3)
            return free >= needed + max(512 * 1024**2, total // 32)
        except (RuntimeError, ValueError, AttributeError) as error:
            if _fatal_cuda_error(error):
                raise
            return False

    def _select_plan(self, h, native, candidates, default):
        # The input is never modified during probing. Benchmark full segment,
        # include native gathers, and reject any bitwise mismatch or slow kernel.
        start = time.perf_counter()
        self.native_measured = False
        try:
            ref, work = h.clone(), h.clone()
            native(ref)

            def measure(fn):
                work.copy_(h)
                fn(work)  # warm compilation and allocator outside the timed interval
                if not _bitwise_equal(work, ref):
                    return None
                times = []
                for _ in range(2):
                    work.copy_(h)
                    ms = _cuda_timed(lambda: fn(work), self.device)
                    if not _bitwise_equal(work, ref):
                        return None
                    times.append(ms)
                return max(times) if all(0 < ms < float("inf") for ms in times) else None

            best = "native"
            baseline = measure(native)
            if baseline is None:
                return default
            best_ms = baseline
            complete = True
            for plan, fn in candidates:
                try:
                    ms = measure(fn)
                except Exception as error:
                    if _fatal_cuda_error(error):
                        raise
                    # The candidate touched scratch only, so safe to retain native.
                    log.debug("[GPU Optimizer] H3 candidate %s unavailable: %s", plan, error)
                    complete = False
                    continue
                if ms is None:
                    complete = False
                if ms is not None and ms < min(baseline * _TUNE_SPEED_RATIO, best_ms):
                    best, best_ms = plan, ms
            # Confirm the native baseline again after warm-up to avoid a cold false win.
            late_native = measure(native)
            if late_native is None or best_ms >= late_native * _TUNE_SPEED_RATIO:
                best, best_ms = "native", late_native or baseline
            self.native_measured = complete and best == "native" and late_native is not None
            self.dispatch_reports.append((tuple(h.shape), h.dtype,
                                          min(baseline, late_native or baseline), best_ms, best))
            return best
        except Exception as error:
            if not _triton_probe_error(error):
                raise
            log.debug("[GPU Optimizer] H3 segment tune unavailable: %s", error)
            return default
        finally:
            self.tune_seconds += time.perf_counter() - start

    def _cached_plan(self, h, native, candidates, default, cache_key):
        saved = self.disk_cache.lookup(cache_key, tuple(plan for plan, _ in candidates) + ("native",))
        if saved == "native":
            self.disk_cache.accepted()
            return saved
        if saved is not None:
            # Never launch a persisted in-place kernel on live activations until
            # the full current segment has matched native on scratch copies.
            try:
                ref, work = h.clone(), h.clone()
                native(ref)
                next(fn for plan, fn in candidates if plan == saved)(work)
                valid = _bitwise_equal(work, ref)
                del ref, work
                if valid:
                    self.disk_cache.accepted()
                    return saved
                self.disk_cache.discard(cache_key)
            except Exception as error:
                if not _triton_probe_error(error):
                    raise
                log.debug("[GPU Optimizer] H3 cached plan unavailable: %s", error)
                return default
        before = len(self.dispatch_reports)
        plan = self._select_plan(h, native, candidates, default)
        # A default returned after an interrupted probe is not a measured win.
        if len(self.dispatch_reports) > before and (plan != "native" or self.native_measured):
            self.disk_cache.record(cache_key, plan)
        return plan

    def _plan(self, h, shift, scale, row, allow_tune=True):
        indexed = isinstance(row, torch.Tensor)
        key = (tuple(h.shape), h.dtype, shift.dtype, scale.dtype,
               shift.stride(0), scale.stride(0), indexed)
        if key in self.plans:
            return self.plans[key]
        if not allow_tune or not self._tune_room(h, indexed):
            return "flat"
        native = lambda t: self.native(t, shift, scale, [(0, t.shape[0], row)])
        candidates = [("flat", lambda t: self._launch(t, shift, scale, row)),
                      ((4, 256), lambda t: self._row_launch(t, shift, scale, row, (4, 256))),
                      ((8, 256), lambda t: self._row_launch(t, shift, scale, row, (8, 256)))]
        plan = self._cached_plan(h, native, candidates, "flat",
                                 ("modulation", key, tuple(shift.shape), tuple(scale.shape)))
        self.plans[key] = plan
        return plan

    def gated_residual(self, x, gate, other, segments):
        native = self.gate_native
        if (not any(isinstance(row, torch.Tensor) for _, _, row in segments)
                or not self._eligible(x, gate, gate)
                or not isinstance(other, torch.Tensor) or other.shape != x.shape or other.dtype != x.dtype
                or other.device != x.device or not other.is_contiguous()
                or x.untyped_storage().data_ptr() == other.untyped_storage().data_ptr()
                or x.untyped_storage().data_ptr() == gate.untyped_storage().data_ptr()):
            return native(x, gate, other, segments)
        end = 0
        for a, b, row in segments:
            if type(a) is not int or type(b) is not int or a != end or not a <= b <= x.shape[0]:
                return native(x, gate, other, segments)
            end = b
        if end != x.shape[0]:
            return native(x, gate, other, segments)
        for a, b, row in segments:
            part, residual = x[a:b], other[a:b]
            # Scalar gates already use native fused addcmul, so do not replace them.
            if (not isinstance(row, torch.Tensor) or part.numel() < _MIN_TUNE_ELEMENTS
                    or part.numel() >= 2**31):
                native(x, gate, other, [(a, b, row)])
                continue
            key = (tuple(part.shape), part.dtype, gate.dtype, gate.stride(0))
            plan = self.gate_plans.get(key)
            if (plan == "native" or (plan is None and not self._tune_room(part, True))
                    or not self._valid_rows(row, b - a, gate.shape[0])):
                native(x, gate, other, [(a, b, row)])
                continue
            if plan is None:
                ref = lambda t: native(t, gate, residual, [(0, t.shape[0], row)])
                candidates = [((4, 256), lambda t: self._gate_launch(t, gate, residual, row, (4, 256))),
                              ((8, 256), lambda t: self._gate_launch(t, gate, residual, row, (8, 256)))]
                plan = self._cached_plan(part, ref, candidates, "native",
                                         ("gate", key, tuple(gate.shape)))
                self.gate_plans[key] = plan
            if plan is None or plan == "native":
                native(x, gate, other, [(a, b, row)])
                continue
            # Never replay an in-place operation after a live launch failure.
            self._gate_launch(part, gate, residual, row, plan)
            self.gate_calls += 1
        return x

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
        log.debug("[GPU Optimizer] H3 modulation %s: %s", h.dtype,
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
        largest = max((b - a for a, b, _ in segments), default=0)
        for a, b, row in segments:
            part = h[a:b]
            if (self.disabled or part.numel() < _MIN_FUSION_ELEMENTS or part.numel() >= 2**31
                    or not self._valid_rows(row, b - a, scale.shape[0])
                    or not self._verify(part, shift, scale, row)):
                self.native(h, shift, scale, [(a, b, row)])
                self.skipped += 1
                continue
            plan = self._plan(part, shift, scale, row, allow_tune=(b - a == largest))
            if plan == "native":
                self.native(h, shift, scale, [(a, b, row)])
                self.skipped += 1
                continue
            if plan == "flat":
                self._launch(part, shift, scale, row)
            else:
                self._row_launch(part, shift, scale, row, plan)
                self.row_tiled_calls += 1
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
    "_run_blocks": """
        def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
            device = h.device
            rope_freqs = rope_rotation_table(self.rope_freqs(layout.position_ids, device), h.dtype)
            patches_replace = transformer_options.get("patches_replace", {})
            blocks_replace = patches_replace.get("dit", {})
            prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(self.blocks), device, transformer_options)
            for i, block in enumerate(self.blocks):
                comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
                transformer_options["block_index"] = i
                if ("double_block", i) in blocks_replace:
                    def block_wrap(args):
                        return {"img": block(args["img"], args["t_emb"], args["mod_segments"], args["rope_freqs"],
                                             transformer_options=args["transformer_options"], attention=args.get("attention"))}
                    h = blocks_replace[("double_block", i)](
                        {"img": h, "t_emb": t_emb, "mod_segments": mod_segments, "rope_freqs": rope_freqs,
                         "layout": layout, "transformer_options": transformer_options},
                        {"original_block": block_wrap})["img"]
                else:
                    h = block(h, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options)
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
            return h
    """,
    "_mod_gate": """
        def _mod_gate(x, gate, other, segments):
            for a, b, row in segments:
                x[a:b].addcmul_(other[a:b], _mod_row(gate, row, x.dtype))
            return x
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
    if "." in __package__:
        from .. import runtime_profile as profile
    else:
        import runtime_profile as profile
    fusion = _H3Fusion(native, kernel, device)
    if _h3_source_matches(gate, "_mod_gate", core.__name__):
        fusion.gate_native = gate
    owner = uuid.uuid4().hex

    @functools.wraps(original)
    def forward(block, *args, **kwargs):
        options = kwargs.get("transformer_options", args[4] if len(args) > 4 else None)
        if not isinstance(options, dict) or options.get(_FUSION_MARK) != owner:
            return original(block, *args, **kwargs)
        return fused_block(block, *args, **kwargs)

    def fused_block(block, x, t_emb, mod_segments, rope_freqs, transformer_options, attention=None):
        attention = block.attn if attention is None else attention
        apply_gate = fusion.gated_residual if fusion.gate_native is not None else gate
        # Native scalar addcmul stays fast; indexed gates may eliminate a full gather.
        if profile.active():
            with profile.phase("AdaLN / projection"):
                shift1, scale1, gate1, shift2, scale2, gate2 = block.adaln_proj(t_emb)
            with profile.phase("normalization / modulation"):
                h = fusion(block.norm1(x), shift1, scale1, mod_segments)
            with profile.phase("attention (incl. QKV / output projection)"):
                attn = attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options)
            with profile.phase("gated residual / normalization / modulation"):
                x = apply_gate(x, gate1, attn, mod_segments)
                del attn
                h = fusion(block.norm2(x), shift2, scale2, mod_segments)
            with profile.phase("MLP (incl. GEMM)"):
                mlp = block.mlp(h)
            with profile.phase("gated residual"):
                return apply_gate(x, gate2, mlp, mod_segments)
        shift1, scale1, gate1, shift2, scale2, gate2 = block.adaln_proj(t_emb)
        h = fusion(block.norm1(x), shift1, scale1, mod_segments)
        x = apply_gate(x, gate1, attention(h, rope_freqs=rope_freqs,
                                          transformer_options=transformer_options), mod_segments)
        h = fusion(block.norm2(x), shift2, scale2, mod_segments)
        return apply_gate(x, gate2, block.mlp(h), mod_segments)

    setattr(forward, _FUSION_MARK, True)
    for name, block in targets:
        add(name, types.MethodType(forward, block))
    # A versioned copy of each inference-only index map allows bounds checking
    # once per map/version rather than every modulation in every block. Keep
    # ComfyUI's native block/prefetch loop and never change external block args.
    loop_name = "diffusion_model._run_blocks"
    native_loop = getattr(type(root), "_run_blocks", None)
    if (len(targets) == len(root.blocks) and loop_name not in patches
            and _h3_source_matches(native_loop, "_run_blocks", core.__name__)
            and getattr(root._run_blocks, "__func__", None) is native_loop):
        try:
            from comfy import model_prefetch
        except ImportError:
            model_prefetch = None
        if model_prefetch is not None:
            @functools.wraps(native_loop)
            def run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
                indexed = any(isinstance(row, torch.Tensor) and row.is_inference()
                              for _, _, row in mod_segments)
                if (indexed and transformer_options.get(_FUSION_MARK) == owner
                        and not transformer_options.get("patches_replace")
                        and not transformer_options.get("patches")
                        and h.device == device and not torch.is_grad_enabled()
                        and not _compiling() and not _capturing(device)
                        and not _has_forward_hooks(self)
                        and not getattr(model_prefetch, "malloc_graph_recording", lambda: False)()):
                    maps = {}
                    try:
                        with torch.inference_mode(False), torch.no_grad():
                            updated = []
                            for a, b, row in mod_segments:
                                if isinstance(row, torch.Tensor) and row.is_inference():
                                    key = id(row)
                                    if key not in maps:
                                        maps[key] = row.clone()
                                    row = maps[key]
                                updated.append((a, b, row))
                    except torch.cuda.OutOfMemoryError as error:
                        if _fatal_cuda_error(error):
                            raise
                    else:
                        mod_segments = updated
                        fusion.versioned_row_maps += len(maps)
                return native_loop(self, h, t_emb, mod_segments, layout, transformer_options)

            setattr(run_blocks, _FUSION_MARK, True)
            add(loop_name, types.MethodType(run_blocks, root))
    _transformer(model)[_FUSION_MARK] = owner
    return fusion, f"fusion=H3 modulation ({len(targets)} blocks)"
