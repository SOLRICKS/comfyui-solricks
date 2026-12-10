# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
"""Opt-in H3 local residual reuse with alternating native block groups."""

import functools
import logging
import math
import types
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, field

import torch

if __package__:
    from . import residual_reuse as reuse
    from .fusion import _has_forward_hooks, _owned_fusion
    from .fusion.h3 import _h3_source_matches
    from .fusion.kernels import _capturing, _compiling, _fatal_cuda_error
else:
    import residual_reuse as reuse
    from fusion import _has_forward_hooks, _owned_fusion
    from fusion.h3 import _h3_source_matches
    from fusion.kernels import _capturing, _compiling, _fatal_cuda_error

log = logging.getLogger("GPUOptimizer")
_MIB = 1024**2
_PREFIX = 2
_TAIL = 2
_WARMUP = 2
_FINAL = 2
# Estimate local residual error against the hidden stream, not the update
# itself. These are approximation heuristics, not perceptual quality bounds.
_MAX_LOCAL_ERROR = 0.30
_MAX_SIGMA_RATIO = 3.0
_MAX_AMPLITUDE_RATIO = 4.0
_GROUP_WIDTH = 5
_MAX_GROUP_ERROR_BUDGET = 0.45
_MIN_SCALE = 0.85
_MAX_SCALE = 1.15


@dataclass
class Session:
    policy: object
    schedule: tuple = ()
    condition: tuple | None = None
    layout: object = None
    last_step: int = -1
    anchors: dict = field(default_factory=dict)
    samples: dict = field(default_factory=dict)
    buffers: dict = field(default_factory=dict)
    pool: list = field(default_factory=list)
    anchor_inputs: dict = field(default_factory=dict)
    sampled_groups: set = field(default_factory=set)
    scores: dict = field(default_factory=dict)
    previous_skips: set = field(default_factory=set)
    input_sample: tuple | None = None
    parity: int | None = None
    consecutive: int = 0
    forwards: int = 0
    reused: int = 0
    skipped: int = 0
    disabled: bool = False
    reasons: Counter = field(default_factory=Counter)
    context: object = None

    def reset_cache(self):
        self.anchors.clear()
        self.samples.clear()
        self.buffers.clear()
        self.pool.clear()
        self.anchor_inputs.clear()
        self.sampled_groups.clear()
        self.scores.clear()
        self.previous_skips.clear()
        self.input_sample = None
        self.parity = None
        self.consecutive = 0


def _sample(h, spans):
    # Sample each modality separately, so a long video cannot hide audio or
    # reference drift. Materialize independent, small FP32 snapshots.
    return tuple(h[a:b:max(1, math.ceil((b-a)/64)), ::max(1, math.ceil(h.shape[1]/128))]
                 .float().clone() for a, b, _ in spans if b > a)


def _groups(count):
    n = count - _PREFIX - _TAIL
    k = max(2, math.ceil(n / _GROUP_WIDTH))
    return tuple((_PREFIX + i*n//k, _PREFIX + (i+1)*n//k) for i in range(k))


def _rms(x):
    return x.square().mean().sqrt()


def _local_error(previous, current, output):
    # Modality-wise normalized prediction error. A large relative residual
    # change may still be a small perturbation of a deep hidden stream.
    if len(previous) != len(current) or len(current) != len(output):
        return None
    return torch.stack(tuple(_rms(a-b) / _rms(y).clamp_min(1e-5)
                             for a,b,y in zip(previous,current,output))).amax()


def _amplitude_ok(previous, current):
    if previous is None or len(previous) != len(current):
        return False
    ratios = []
    for a,b in zip(previous,current):
        x,y = _rms(a),_rms(b)
        ratios.append(torch.maximum(x,y) / torch.minimum(x,y).clamp_min(1e-4))
    v = float(torch.stack(ratios).amax().item())
    return math.isfinite(v) and v <= _MAX_AMPLITUDE_RATIO


def _apply_residual(h, residual, before, spans):
    # Only small samples are converted to FP32. Residual application is one
    # in-place operation per modality; no full-size prediction allocation.
    current = _sample(h, spans)
    for (a,b,_), old, new in zip(spans, before, current):
        base = _rms(old)
        ratio = torch.where(base > 1e-4, _rms(new)/base.clamp_min(1e-4),
                            torch.ones_like(base))
        scale = torch.nan_to_num(ratio, nan=1.0, posinf=1.0, neginf=1.0).clamp(_MIN_SCALE,_MAX_SCALE).to(h.dtype)
        h[a:b].addcmul_(residual[a:b], scale)
    return h


def _room(h, copies):
    free, total = torch.cuda.mem_get_info(h.device)
    # Reserve room for the native prefetch queue and its temporary workspaces.
    reserve = max(768 * _MIB, total // 16)
    # Credit only a bounded part of idle PyTorch allocator space, never
    # offloaded model weights or speculative AIMDO-reclaimable mappings.
    slack = max(0, torch.cuda.memory_reserved(h.device) - torch.cuda.memory_allocated(h.device))
    available = min(total, free + min(slack, total // 8))
    need = copies * h.numel() * h.element_size()
    return available >= reserve + need and need <= total // 8


def _has_patches(value):
    if isinstance(value, dict):
        return any(_has_patches(v) for v in value.values())
    return bool(value)


def _attention_supported(options):
    override = options.get("optimized_attention_override")
    if override is None:
        return True
    module = getattr(override, "__module__", type(override).__module__)
    # Veda derives its step from sigma, rather than counting prior blocks.
    # Unknown stateful overrides are not assumed to be safe to skip.
    return (module.endswith("veda_comfy.comfy_patch")
            or (type(override).__name__ == "_Attention" and module.endswith("GPUOptimizer")))


def _options_key(options, h, layout, mod_segments):
    uuids = options.get("uuids")
    if (options.get("cond_or_uncond") != [0] or not isinstance(uuids, (tuple, list))
            or len(uuids) != 1 or _has_patches(options.get("patches"))
            or _has_patches(options.get("patches_replace"))
            or options.get("control") or options.get("hooks")):
        return None
    spans = tuple(getattr(layout, "segments", ()))
    signature = getattr(layout, "signature", None)
    if (not spans or signature is None or any(type(a) is not int or type(b) is not int
            or not 0 <= a < b <= h.shape[0] for a, b, _ in spans)
            or spans[0][0] != 0 or spans[-1][1] != h.shape[0]
            or any(a[1] != b[0] for a,b in zip(spans,spans[1:]))):
        return None
    # Per-token denoise masks have a different timestep for individual tokens.
    # Never approximate those layouts; scalar first/last/reference rows are OK.
    if not mod_segments or any(type(row) is not int for _, _, row in mod_segments):
        return None
    return (tuple(uuids), tuple(h.shape), h.dtype, h.device, tuple(signature), spans,
            tuple((a, b) for a, b, _ in mod_segments))


class H3Policy(reuse.ReusePolicy):
    def __init__(self, root, device, core, prefetch, native):
        self.root, self.device = root, device
        self.core, self.prefetch, self.native = core, prefetch, native
        self.count = len(root.blocks)
        self.groups = _groups(self.count)

    def new_session(self):
        return Session(self)

    def _pause(self):
        recording = getattr(self.prefetch, "malloc_graph_recording", lambda: False)
        if recording():
            # Cached tensors must outlive ComfyUI's native allocation graph.
            # The public pause context keeps them out of its replay arena.
            return self.prefetch.pause_malloc_graph(sync=True)
        return nullcontext()

    def _step(self, state, h, segments, layout, options):
        def reject(reason):
            state.reasons[reason] += 1
            return None

        if (state.disabled or type(h) is not torch.Tensor or h.ndim != 2
                or not h.is_contiguous() or h.device != self.device
                or h.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            return reject("activation-layout")
        if (torch.is_grad_enabled() or _compiling() or _capturing(self.device)
                or len(self.root.blocks) != self.count or _has_forward_hooks(self.root)):
            return reject("runtime-hooks-or-capture")
        if (getattr(self.prefetch, "malloc_graph_recording", lambda: False)()
                and not callable(getattr(self.prefetch, "pause_malloc_graph", None))):
            return reject("allocation-pause-API")
        if not _attention_supported(options):
            return reject("external-attention-override")
        key = _options_key(options, h, layout, segments)
        if key is None:
            return reject("conditioning-or-indexed-segments")
        schedule, sigma = options.get("sample_sigmas"), options.get("sigmas")
        if (type(schedule) is not torch.Tensor or schedule.ndim != 1
                or not 5 <= schedule.numel() <= 129 or type(sigma) is not torch.Tensor
                or sigma.numel() != 1):
            return reject("schedule-metadata")
        values = tuple(schedule.detach().cpu().tolist())
        if (not all(math.isfinite(v) for v in values) or values[-1] < 0
                or any(a <= b for a, b in zip(values, values[1:]))):
            return reject("nonmonotonic-schedule")
        step = state.last_step + 1
        if (step >= len(values)-1 or not math.isclose(float(sigma.item()), values[step],
                                                      rel_tol=1e-5, abs_tol=1e-7)):
            return reject("sigma-sequence")
        if step == 0:
            state.condition, state.schedule, state.layout = key, values, layout
        elif key != state.condition or values != state.schedule:
            return reject("conditioning-changed")
        elif layout is not state.layout:
            # Some ComfyUI versions reconstruct an equivalent packed layout.
            # Its CPU coordinates must match exactly, not just its dimensions.
            old_pos, new_pos = state.layout.position_ids, layout.position_ids
            if (type(old_pos) is not torch.Tensor or type(new_pos) is not torch.Tensor
                    or old_pos.device.type != "cpu" or new_pos.device.type != "cpu"
                    or not torch.equal(old_pos, new_pos)):
                return reject("packed-layout-changed")
        state.last_step = step
        return step

    def _allocate(self, state, h, spans):
        if state.input_sample is not None:
            return True
        slots = math.ceil(len(self.groups)/2)+1
        try:
            if not _room(h, slots+2):
                return False
            # Persistent buffers allocated outside the native allocation graph.
            # One pause for the entire cache, not a sync at each group boundary.
            with self._pause():
                state.pool = [torch.empty_like(h) for _ in range(slots)]
                sample = _sample(h,spans)
                state.input_sample = tuple(torch.empty_like(x) for x in sample)
                state.samples = {i:tuple(torch.empty_like(x) for x in sample)
                                 for i in range(len(self.groups))}
                state.anchor_inputs = {i:tuple(torch.empty_like(x) for x in sample)
                                       for i in range(len(self.groups))}
        except (RuntimeError, ValueError, AttributeError) as error:
            if _fatal_cuda_error(error):
                raise
            state.reset_cache()
            return False
        return True

    def _select(self, state, step):
        previous = state.schedule[step-2] - state.schedule[step-1]
        current = state.schedule[step-1] - state.schedule[step]
        if previous <= 0 or current <= 0 or current > previous * _MAX_SIGMA_RATIO:
            state.reasons['sigma-spacing'] += 1
            return set()
        # Never reuse adjacent groups or a group twice in consecutive steps.
        # Rank the two alternating patterns by their observed local errors.
        choices = []
        ratio = max(1.0, min(current/previous, 2.0))
        remaining = (len(state.schedule)-1)//4 * (self.count-_PREFIX-_TAIL) - state.skipped
        for parity in (0,1):
            selected = set()
            score = 0.0
            count = 0
            error_budget = 0.0
            # Admit the lowest estimated error groups first, with a combined
            # per-forward heuristic budget as well as a per-group limit.
            for i in sorted(range(len(self.groups)), key=lambda k:state.scores.get(k,math.inf)):
                a,b = self.groups[i]
                anchor = state.anchors.get(i)
                error = state.scores.get(i, math.inf) * ratio
                if (i%2 != parity or i in state.previous_skips or anchor is None
                        or anchor[0] != step-1 or not math.isfinite(error)
                        or error > _MAX_LOCAL_ERROR or count+b-a > remaining
                        or error_budget + error**2 > _MAX_GROUP_ERROR_BUDGET**2):
                    continue
                selected.add(i)
                count += b-a
                score += error*(b-a)
                error_budget += error**2
            # Prefer more valid native calls avoided; quality breaks ties.
            choices.append((count, -score, parity, selected))
        count, _, parity, selected = max(choices, key=lambda x:(x[0],x[1]))
        if not selected:
            state.reasons['local-error-or-freshness'] += 1
        return selected

    def _record_scores(self, state, pending):
        if not pending:
            return
        # All diagnostics transferred in a single small synchronization. Cache
        # validity also checks every element via aminmax, without a boolean
        # full-size temporary. Nothing is replayed after an in-place error.
        keys, values = [], []
        for i, error, buffer in pending:
            if error is None:
                continue
            if buffer is not None:
                lo,hi = torch.aminmax(buffer)
                finite = (torch.isfinite(lo) & torch.isfinite(hi)
                          & (lo >= -torch.finfo(buffer.dtype).max/8)
                          & (hi <= torch.finfo(buffer.dtype).max/8))
            else:
                finite = torch.isfinite(error)
            keys.append(i)
            values.append(torch.where(finite,error,torch.full_like(error,float('inf'))))
        if keys:
            for i, score in zip(keys,torch.stack(values).tolist()):
                state.scores[i] = score
                if not math.isfinite(score):
                    state.anchors.pop(i,None)

    def _execute(self, state, h, t_emb, segments, rope, options, spans, step, selected, capture):
        # One native queue per forward, with precisely the retained blocks.
        # Skip groups never request weights or enter the native prefetch stream.
        by_start = {a:(i,b) for i,(a,b) in enumerate(self.groups)}
        by_end = {b-1:i for i,(a,b) in enumerate(self.groups)}
        omitted = {j for i in selected for j in range(*self.groups[i])}
        queue = self.prefetch.make_prefetch_queue([b for j,b in enumerate(self.root.blocks)
                                                   if j not in omitted],h.device,options)
        # A slot is released immediately after its cached residual is queued
        # on the current stream. Alternating groups need only half the full
        # cache plus one spare, not two complete sets of block activations.
        for group in tuple(state.buffers):
            if group not in selected:
                state.pool.append(state.buffers.pop(group))
                state.anchors.pop(group,None)
        pending = []
        before = None
        i = 0
        while i < self.count:
            if i in by_start:
                group, end = by_start[i]
                if group in selected:
                    _, anchor_before = state.anchors[group]
                    _apply_residual(h,state.buffers[group],anchor_before,spans)
                    state.pool.append(state.buffers.pop(group))
                    state.anchors.pop(group,None)
                    i = end
                    continue
                if step < _WARMUP or group in capture:
                    before = _sample(h,spans)
                if group in capture:
                    # No cache allocation inside native graph scopes.
                    if state.pool:
                        state.buffers[group] = state.pool.pop()
                        state.buffers[group].copy_(h)
                    else:
                        state.reasons['cache-slot-unavailable'] += 1
            block = self.root.blocks[i]
            self.prefetch.prefetch_queue_pop(queue,h.device,block,malloc_scope='block')
            options['block_index'] = i
            h = block(h,t_emb,segments,rope,transformer_options=options)
            if i in by_end and before is not None:
                group = by_end[i]
                after = _sample(h,spans)
                residual = tuple(y-x for x,y in zip(before,after))
                old = state.samples[group] if group in state.sampled_groups else None
                # Warmup step 1 measures relative local residual energy; step 2
                # measures prediction error against the previous native sample.
                error = (_local_error(old,residual,after) if old is not None
                         else _local_error(tuple(torch.zeros_like(x) for x in residual),residual,after))
                buffer = state.buffers.get(group)
                if buffer is not None:
                    torch.sub(h,buffer,out=buffer)
                    for dst,src in zip(state.anchor_inputs[group],before):
                        dst.copy_(src)
                    state.anchors[group] = (step,state.anchor_inputs[group])
                pending.append((group,error,buffer))
                for dst,src in zip(state.samples[group],residual):
                    dst.copy_(src)
                state.sampled_groups.add(group)
                before = None
            i += 1
        self.prefetch.prefetch_queue_pop(queue,h.device,None,malloc_scope='block')
        self._record_scores(state,pending)
        return h

    def run(self, h, t_emb, mod_segments, layout, transformer_options):
        state = reuse._ACTIVE.get()
        native = lambda: self.native(h,t_emb,mod_segments,layout,transformer_options)
        if state is None or state.policy is not self or state.disabled:
            return native()
        step = self._step(state,h,mod_segments,layout,transformer_options)
        if step is None:
            state.disabled = True
            log.debug('[GPU Optimizer] H3 Fast native fallback: %s',next(reversed(state.reasons)))
            state.reset_cache()
            return native()
        state.forwards += 1
        n = len(state.schedule)-1
        budget = n//4*(self.count-_PREFIX-_TAIL)
        if n < _WARMUP+_FINAL+1 or step >= n-_FINAL or state.skipped >= budget:
            state.reasons['final-or-budget'] += 1
            state.reset_cache()
            return native()
        # FP16 has a smaller exponent range; reuse is not used for it until
        # overflow behavior of the residual path is validated on real devices.
        if h.dtype == torch.float16:
            state.reasons['fp16-range'] += 1
            state.reset_cache()
            return native()
        spans = tuple(layout.segments)
        if not self._allocate(state,h,spans):
            state.reasons['cache-memory'] += 1
            state.disabled = True
            state.reset_cache()
            return native()
        input_sample = _sample(h,spans)
        selected = set()
        if step >= _WARMUP:
            if _amplitude_ok(state.input_sample,input_sample):
                selected = self._select(state,step)
            else:
                state.reasons['input-amplitude'] += 1
            if log.isEnabledFor(logging.DEBUG):
                scores = ', '.join(f'{i}:{v:.3f}' for i,v in sorted(state.scores.items()))
                log.debug('[GPU Optimizer] H3 Fast step %d: local error [%s]; selected groups %s',
                          step+1,scores,sorted(selected))
        else:
            state.reasons['warmup'] += 1
        for dst,src in zip(state.input_sample,input_sample):
            dst.copy_(src)
        # Preserve native rope, attention overrides, block numbering and casts.
        rope = self.core.rope_rotation_table(self.root.rope_freqs(layout.position_ids,h.device),h.dtype)
        capture = set()
        if step == 1:
            # Choose the first pattern from observed warmup residual energy.
            state.parity = min((0,1),key=lambda p:sum(state.scores.get(i,math.inf)
                                for i in range(p,len(self.groups),2)))
            capture = set(range(state.parity,len(self.groups),2))
        elif step >= _WARMUP and step+1 < n-_FINAL:
            planned = sum(self.groups[i][1]-self.groups[i][0] for i in selected)
            if state.skipped+planned < budget:
                state.parity = 1-(state.parity if state.parity is not None else 0)
                capture = set(range(state.parity,len(self.groups),2))
        h = self._execute(state,h,t_emb,mod_segments,rope,transformer_options,spans,step,selected,capture)
        state.previous_skips = selected
        if selected:
            count = sum(self.groups[i][1]-self.groups[i][0] for i in selected)
            state.reused += 1
            state.skipped += count
            log.debug('[GPU Optimizer] H3 Fast: %d blocks omitted from native prefetch queue (groups %s)',count,sorted(selected))
        return h


def setup(model, device):
    """Return None status for non-H3 models so Lumina setup can continue."""
    try:
        from comfy.ldm.minimax import model as core
        from comfy import model_prefetch as prefetch
        root = model.get_model_object("diffusion_model")
    except (ImportError, OSError, AttributeError, KeyError, TypeError):
        return None, None
    if not isinstance(root, getattr(core, "MiniMaxH3Model", ())):
        return None, None
    loop_name = "diffusion_model._run_blocks"
    original = getattr(type(root), "_run_blocks", None)
    if (not callable(original) or not _h3_source_matches(original, "_run_blocks", core.__name__)
            or not callable(getattr(prefetch, "make_prefetch_queue", None))
            or not callable(getattr(prefetch, "prefetch_queue_pop", None))
            or not isinstance(root.blocks, torch.nn.ModuleList) or len(root.blocks) < 12
            or _has_forward_hooks(root)):
        return None, "reuse=H3 native loop incompatible"
    # Veda's override operates within attention and derives step from sigmas.
    # Do not accept arbitrary block replacement / model wrapper semantics.
    options = model.model_options.get("transformer_options", {})
    if (_has_patches(options.get("patches")) or _has_patches(options.get("patches_replace"))
            or getattr(model, "hook_patches", None) or getattr(model, "forced_hooks", None)):
        return None, "reuse=H3 external block patches retained"
    patches = getattr(model, "object_patches", {})
    if any(name in patches for name in ("diffusion_model", "diffusion_model.blocks",
                                         "diffusion_model.forward", "diffusion_model._forward")):
        return None, "reuse=H3 external forward retained"
    for i, block in enumerate(root.blocks):
        path = f"diffusion_model.blocks.{i}"
        patched = patches.get(path+".forward")
        if (type(block) is not core.DiTBlock or path in patches
                or (patched is not None and not _owned_fusion(patched))):
            return None, "reuse=H3 external block retained"
    patched = patches.get(loop_name)
    if patched is not None and (not _owned_fusion(patched) or getattr(patched, "__self__", None) is not root):
        return None, "reuse=H3 external loop retained"
    if patched is None and getattr(root._run_blocks, "__func__", None) is not original:
        return None, "reuse=H3 already-patched loop retained"
    native = patched if patched is not None else root._run_blocks
    policy = H3Policy(root, device, core, prefetch, native)

    @functools.wraps(original)
    def run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
        return policy.run(h, t_emb, mod_segments, layout, transformer_options)

    setattr(run_blocks, reuse._MARK, policy)
    model.add_object_patch(loop_name, types.MethodType(run_blocks, root))
    return policy, f"reuse=H3 alternating local residual groups ({len(policy.groups)} groups; approximate)"
