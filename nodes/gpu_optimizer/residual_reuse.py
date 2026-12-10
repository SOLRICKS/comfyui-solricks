# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

"""Sampler-local, approximate middle-block reuse for the native Lumina transformer."""

import ast
import inspect
import logging
import math
import textwrap
import types
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import torch

if __package__:
    from .fusion import _has_forward_hooks, _owned_fusion, _source_matches, _source_tree
    from .fusion.zimage import _BLOCK as _LUMINA_BLOCK
    from .fusion.kernels import _capturing, _compiling, _fatal_cuda_error
    from . import memory_scheduler
else:
    from fusion import _has_forward_hooks, _owned_fusion, _source_matches, _source_tree
    from fusion.zimage import _BLOCK as _LUMINA_BLOCK
    from fusion.kernels import _capturing, _compiling, _fatal_cuda_error
    import memory_scheduler

log = logging.getLogger("GPUOptimizer")
MODE = "Fast"
KEY = "solricks.gpu_optimizer.reuse"
KIND = "diffusion_model"
_MARK = "_solricks_residual_reuse"
_ACTIVE = ContextVar("solricks_reuse_session", default=None)
_FRAME = ContextVar("solricks_reuse_forward", default=None)
_WARMUP = 2
_FINAL_STEPS = 3
_TAIL = 2
_MAX_CONSECUTIVE = 1
_REUSE_STEP_DIVISOR = 4
_MAX_SIGNAL_DRIFT = 0.45
_MAX_RESIDUAL_DRIFT = 0.45
_MAX_EXTRAPOLATION = 0.5
_MIB = 1024**2
_MAX_RESIDUAL = 128 * _MIB
_MIN_HEADROOM = 768 * _MIB

# Match the native loop, not an assumed block numbering convention. All other
# native forward logic (embedding, refiners, masks, and the final head) runs.
_LOOP = _source_tree('''
for i, layer in enumerate(self.layers):
    transformer_options["block_index"] = i
    img = layer(img, mask, freqs_cis, adaln_input, timestep_zero_index=timestep_zero_index, transformer_options=transformer_options)
    if "double_block" in patches:
        for p in patches["double_block"]:
            out = p({"img": img[:, cap_size[0]:], "img_input": img_input[:, cap_size[0]:], "txt": img[:, :cap_size[0]], "pe": freqs_cis[:, cap_size[0]:], "vec": adaln_input, "x": x, "block_index": i, "transformer_options": transformer_options})
            if "img" in out:
                img[:, cap_size[0]:] = out["img"]
            if "txt" in out:
                img[:, :cap_size[0]] = out["txt"]
''')

_BLOCK = _source_tree(_LUMINA_BLOCK)


def _loop_matches(fn, module):
    if (not inspect.isfunction(fn) or fn.__module__ != module
            or getattr(fn, "__wrapped__", None) is not None):
        return False
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        body = tree.body[0].body
        loops = [n for n in body if isinstance(n, ast.For)]
        return len(loops) == 1 and ast.dump(ast.Module(body=loops, type_ignores=[]), include_attributes=False) == _LOOP
    except (OSError, TypeError, SyntaxError, AttributeError, IndexError):
        return False


def owned(value):
    return isinstance(getattr(getattr(value, "__func__", None), _MARK, None), ReusePolicy)


def _meta(tensor):
    return (tuple(tensor.shape), tensor.dtype, tensor.device)


def _same_tensor(previous, current):
    return (previous is not None and _meta(previous) == _meta(current)
            and torch.equal(previous, current))


def _sample(tensor):
    rows = max(1, math.ceil(tensor.shape[-2] / 64))
    cols = max(1, math.ceil(tensor.shape[-1] / 128))
    return tensor[:, ::rows, ::cols].float()


def _drift(current, previous):
    delta = (current - previous).square().mean(dim=(-2, -1)).sqrt()
    scale = torch.maximum(current.square().mean(dim=(-2, -1)),
                          previous.square().mean(dim=(-2, -1))).sqrt()
    return (delta / scale.clamp_min(1e-6)).amax()


def _stable(current, previous, residual, older):
    # Sampled drift limits are conservative heuristics, not image equivalence.
    signal = _drift(current, previous)
    middle = _drift(_sample(residual), _sample(older))
    return bool(torch.isfinite(signal) & torch.isfinite(middle)
                & (signal <= _MAX_SIGNAL_DRIFT) & (middle <= _MAX_RESIDUAL_DRIFT))


def _headroom(device, needed):
    try:
        free, _ = torch.cuda.mem_get_info(device)
        return free >= needed + _MIN_HEADROOM
    except (RuntimeError, ValueError, AttributeError) as error:
        if _fatal_cuda_error(error):
            raise
        return False


@dataclass
class _Session:
    policy: object
    schedule: tuple = ()
    last_step: int = -1
    context: torch.Tensor | None = None
    condition: tuple | None = None
    residual: torch.Tensor | None = None
    older: torch.Tensor | None = None
    signal: torch.Tensor | None = None
    anchor_step: int = -1
    older_step: int = -1
    consecutive: int = 0
    forwards: int = 0
    reused: int = 0
    skipped: int = 0
    disabled: bool = False
    reasons: Counter = field(default_factory=Counter)

    def reset_cache(self):
        self.residual = self.older = self.signal = None
        self.anchor_step = self.older_step = -1
        self.consecutive = 0

    def refresh(self, frame):
        if frame.residual is None:
            self.reset_cache()
            return
        self.older, self.older_step = self.residual, self.anchor_step
        self.residual, self.anchor_step = frame.residual, frame.step
        self.signal = frame.signal
        self.consecutive = 0

    def extrapolation(self, step):
        previous = self.schedule[self.older_step] - self.schedule[self.anchor_step]
        current = self.schedule[self.anchor_step] - self.schedule[step]
        if previous <= 0 or current <= 0 or current > previous * 2.5:
            return None
        return min(current / previous, _MAX_EXTRAPOLATION)


@dataclass
class _Forward:
    session: _Session
    step: int
    first: torch.Tensor | None = None
    signal: torch.Tensor | None = None
    residual: torch.Tensor | None = None
    reuse: bool = False
    reconstructed: torch.Tensor | None = None
    visited: int = 0

    def block(self, index, native, x, args, kwargs):
        state = self.session
        last_middle = state.policy.count - _TAIL - 1
        self.visited += 1
        if index == 0:
            out = native(x, *args, **kwargs)
            if self.step >= len(state.schedule) - 1 - _FINAL_STEPS:
                state.reasons["warmup-or-final"] += 1
                state.reset_cache()
                return out
            if state.reused >= (len(state.schedule) - 1) // _REUSE_STEP_DIVISOR:
                state.reasons["reuse-budget"] += 1
                state.reset_cache()
                return out
            if (type(x) is torch.Tensor and type(out) is torch.Tensor and x.ndim == 3
                    and _meta(x) == _meta(out) and x.shape[0] == 1
                    and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
                    and out.numel() * out.element_size() <= _MAX_RESIDUAL
                    and _headroom(x.device, 4 * out.numel() * out.element_size())):
                try:
                    self.first = out
                    sample = _sample(out)
                    self.signal = torch.stack((sample, sample - _sample(x)))
                    if self.step < _WARMUP:
                        state.reasons["warmup-or-final"] += 1
                    elif (state.consecutive >= _MAX_CONSECUTIVE or state.older is None
                          or state.residual is None or state.signal is None):
                        state.reasons["refresh"] += 1
                    elif (_meta(state.residual) != _meta(out) or _meta(state.older) != _meta(out)
                          or _meta(state.signal) != _meta(self.signal)):
                        state.reasons["activation-or-memory"] += 1
                    elif not _stable(self.signal, state.signal, state.residual, state.older):
                        state.reasons["signal-drift"] += 1
                    else:
                        ratio = state.extrapolation(self.step)
                        if ratio is None:
                            state.reasons["sigma-spacing"] += 1
                        else:
                            # Predict from two native anchors, never from a reused result.
                            # Allocate before skipping any native block.
                            reconstructed = torch.lerp(state.older, state.residual, 1.0 + ratio)
                            reconstructed.add_(out)
                            if bool(torch.isfinite(reconstructed).all()):
                                self.reconstructed = reconstructed
                                self.reuse = True
                                self.first = None
                            else:
                                state.reasons["nonfinite-reconstruction"] += 1
                except torch.cuda.OutOfMemoryError as error:
                    if _fatal_cuda_error(error):
                        raise
                    state.reset_cache()
                    state.reasons["cache-memory"] += 1
                    self.first = self.signal = self.reconstructed = None
            else:
                state.reasons["activation-or-memory"] += 1
            return out
        if self.reuse and index <= last_middle:
            state.skipped += 1
            if index == last_middle:
                out = self.reconstructed
                self.reconstructed = None
                return out
            return x
        out = native(x, *args, **kwargs)
        if index == last_middle and self.first is not None:
            # Keep only the middle residual, in the original activation dtype.
            if _meta(out) == _meta(self.first):
                try:
                    residual = out - self.first
                    if bool(torch.isfinite(residual).all()):
                        self.residual = residual
                    else:
                        state.reasons["nonfinite-residual"] += 1
                except torch.cuda.OutOfMemoryError as error:
                    if _fatal_cuda_error(error):
                        raise
                    state.reasons["cache-memory"] += 1
            self.first = None
        return out


class ReusePolicy:
    def __init__(self, root, device, original):
        self.root = root
        self.device = device
        self.original = original
        self.count = len(root.layers)

    def __deepcopy__(self, memo):
        memo[id(self)] = self
        return self

    def _step(self, state, x, context, num_tokens, mask, options):
        if (state.disabled or type(x) is not torch.Tensor or x.ndim != 4 or x.shape[0] != 1
                or x.device != self.device or type(context) is not torch.Tensor
                or context.device != x.device or mask is not None or not isinstance(num_tokens, int)
                or options.get("cond_or_uncond") != [0]
                or options.get("patches") or options.get("patches_replace")
                or options.get("control") or options.get("hooks")):
            return None
        uuids = options.get("uuids")
        if not isinstance(uuids, (tuple, list)) or len(uuids) != 1:
            return None
        schedule, sigma = options.get("sample_sigmas"), options.get("sigmas")
        if (type(schedule) is not torch.Tensor or schedule.ndim != 1 or not _WARMUP + _FINAL_STEPS + 2 <= schedule.numel() <= 129
                or type(sigma) is not torch.Tensor or sigma.numel() != 1):
            return None
        values = tuple(schedule.detach().cpu().tolist())
        if (not all(math.isfinite(v) for v in values) or values[-1] < 0
                or any(a <= b for a, b in zip(values, values[1:]))):
            return None
        step = state.last_step + 1
        if step >= len(values) - 1 or not math.isclose(float(sigma.item()), values[step], rel_tol=1e-6, abs_tol=1e-7):
            return None
        key = (_meta(x), tuple(uuids), num_tokens)
        if step == 0:
            state.schedule = values
            # Cache conditioning only for this sampler; never reuse across prompts.
            if context.numel() * context.element_size() > 32 * _MIB:
                return None
            try:
                state.context = context.detach().clone()
            except torch.cuda.OutOfMemoryError as error:
                if _fatal_cuda_error(error):
                    raise
                state.reasons["cache-memory"] += 1
                return None
            state.condition = key
        elif values != state.schedule or key != state.condition or not _same_tensor(state.context, context):
            return None
        state.last_step = step
        return step

    def __call__(self, executor, x, timesteps, context, num_tokens, attention_mask=None, **kwargs):
        def native():
            return executor(x, timesteps, context, num_tokens, attention_mask, **kwargs)

        state = _ACTIVE.get()
        if state is None or state.policy is not self or state.disabled:
            return native()
        # Do not bypass custom forward wrappers or apply an incomplete block patch.
        options = kwargs.get("transformer_options", {})
        other = [w for w in getattr(executor, "wrappers", ())
                 if w is not self and not isinstance(w, memory_scheduler.MemoryPolicy)]
        if (getattr(executor, "class_obj", None) is not self.root
                or len(self.root.layers) != self.count
                or getattr(getattr(executor, "original", None), "__func__", None) is not self.original
                or other or torch.is_grad_enabled() or _compiling() or _capturing(self.device)
                or not isinstance(options, dict) or _has_forward_hooks(self.root)
                or any(getattr(getattr(layer.forward, "__func__", None), _MARK, None) is not self
                       for layer in self.root.layers)
                or any(key not in {"transformer_options", "control"} for key in kwargs)
                or kwargs.get("control") is not None):
            state.disabled = True
            state.reasons["runtime-compatibility"] += 1
            state.reset_cache()
            return native()
        step = self._step(state, x, context, num_tokens, attention_mask, options)
        if step is None:
            state.disabled = True
            state.reasons["schedule-or-conditioning"] += 1
            state.reset_cache()
            return native()
        frame = _Forward(state, step)
        token = _FRAME.set(frame)
        try:
            result = native()
        finally:
            _FRAME.reset(token)
        state.forwards += 1
        if frame.visited != self.count:
            state.disabled = True
            state.reset_cache()
        elif frame.reuse:
            state.consecutive += 1
            state.reused += 1
        else:
            state.refresh(frame)
        return result


def _method(policy, index, layer, native=None):
    if native is None:
        native = layer.forward

    def forward(self, x, *args, **kwargs):
        frame = _FRAME.get()
        if frame is None or frame.session.policy is not policy:
            return native(x, *args, **kwargs)
        return frame.block(index, native, x, args, kwargs)

    setattr(forward, _MARK, policy)
    return types.MethodType(forward, layer)


@contextmanager
def scope(policy, summary: list[str] | None = None):
    state = (policy.new_session() if callable(getattr(policy, "new_session", None)) else _Session(policy)) if policy is not None else None
    token = _ACTIVE.set(state)
    try:
        yield
    finally:
        _ACTIVE.reset(token)
        if state is not None:
            if summary is not None:
                message = (f"Fast: {state.reused}/{state.forwards} reused forwards, "
                           f"{state.skipped} blocks skipped"
                           + (" (native fallback)" if state.disabled else ""))
                reason = getattr(policy, "no_reuse_reason", None)
                reason = reason(state) if callable(reason) else None
                if reason:
                    message += f" ({reason})"
                summary.append(message)
            log.debug("[GPU Optimizer] Fast: %d reused forwards, %d skipped transformer blocks; %d eligible forwards%s",
                     state.reused, state.skipped, state.forwards,
                     "; native retained for unsupported calls" if state.disabled else "")
            if state.reasons:
                log.debug("[GPU Optimizer] Fast native reasons: %s", " | ".join(
                    f"{name}={count}" for name, count in state.reasons.most_common()))
            state.reset_cache()
            state.context = None


def clear(model):
    wrappers = model.get_wrappers(KIND, KEY)
    if any(isinstance(w, ReusePolicy) for w in wrappers):
        model.remove_wrappers_with_key(KIND, KEY)
        for wrapper in wrappers:
            if not isinstance(wrapper, ReusePolicy):
                model.add_wrapper_with_key(KIND, KEY, wrapper)


def setup(model, device):
    try:
        from comfy.ldm.lumina import model as core
        from comfy.patcher_extension import WrappersMP
        root = model.get_model_object("diffusion_model")
    except (ImportError, OSError, AttributeError, KeyError, TypeError):
        return None, "reuse=API unavailable"
    if (type(root) is not getattr(core, "NextDiT", None)
            or getattr(WrappersMP, "DIFFUSION_MODEL", None) != KIND
            or not callable(getattr(model, "add_object_patch", None))
            or not _loop_matches(getattr(type(root), "_forward", None), core.__name__)
            or getattr(root._forward, "__func__", None) is not type(root)._forward
            or not isinstance(root.layers, torch.nn.ModuleList) or len(root.layers) < 8
            or len({id(layer) for layer in root.layers}) != len(root.layers)
            or getattr(root, "clip_text_pooled_proj", None) is not None
            or _has_forward_hooks(root)):
        return None, "reuse=model or forward unsupported"
    options = model.model_options.get("transformer_options", {})
    if (options.get("patches") or options.get("patches_replace")
            or model.model_options.get("model_function_wrapper")
            or getattr(model, "hook_patches", None) or getattr(model, "forced_hooks", None)
            or any(w for key, group in options.get("wrappers", {}).items()
                   if key in (KIND, "apply_model", "predict_noise", "calc_cond_batch")
                   for wrappers in group.values() for w in wrappers
                   if not isinstance(w, memory_scheduler.MemoryPolicy))):
        return None, "reuse=existing model extensions retained"
    patches = getattr(model, "object_patches", {})
    if any(name in patches for name in ("diffusion_model", "diffusion_model.layers", "diffusion_model._forward", "diffusion_model.forward")):
        return None, "reuse=existing forward patch retained"
    forwards = []
    for i, layer in enumerate(root.layers):
        path = f"diffusion_model.layers.{i}"
        patched = patches.get(path + ".forward")
        if (type(layer) is not getattr(core, "JointTransformerBlock", None)
                or not layer.modulation or getattr(layer.forward, "__func__", None) is not type(layer).forward
                or not _source_matches(type(layer).forward, _BLOCK, core.__name__)
                or path in patches
                or (path + ".forward" in patches and (not _owned_fusion(patched)
                    or getattr(patched, "__self__", None) is not layer
                    or getattr(getattr(patched, "__func__", None), "__wrapped__", None) is not type(layer).forward))):
            return None, "reuse=existing or unsupported block retained"
        forwards.append(patched if patched is not None else layer.forward)
    policy = ReusePolicy(root, device, type(root)._forward)
    for i, layer in enumerate(root.layers):
        # Preserve the exact pointwise adapter inside the optional reuse path.
        model.add_object_patch(f"diffusion_model.layers.{i}.forward", _method(policy, i, layer, forwards[i]))
    model.add_wrapper_with_key(KIND, KEY, policy)
    return policy, f"reuse=adaptive middle-block cache ({policy.count - 1 - _TAIL} blocks; approximate)"
