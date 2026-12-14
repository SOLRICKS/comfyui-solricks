# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

"""Static pointwise adapters for fingerprinted ComfyUI methods."""

import hashlib
import inspect

import torch

from . import _broadcast_operand, _source_digest


def _source(fn):
    lines = inspect.getsource(fn).replace('\r\n', '\n').splitlines()
    prefix = lines[0][:len(lines[0]) - len(lines[0].lstrip())]
    return '\n'.join(line[len(prefix):] if line.startswith(prefix) else line
                     for line in lines).strip()


def _fingerprint(source):
    return hashlib.sha256(source.encode('utf-8')).hexdigest()


def _verified_source(fn, module):
    if (not inspect.isfunction(fn) or fn.__module__ != module
            or getattr(fn, '__wrapped__', None) is not None or fn.__code__.co_freevars):
        return None
    try:
        return _source(fn)
    except (OSError, TypeError):
        return None


class Ops:
    def __init__(self, fusion):
        self.fusion = fusion

    def gated(self, x, left, right):
        return self.fusion(3, lambda: x + left * right, x,
                           _broadcast_operand(x, left), _broadcast_operand(x, right))

    def gated_inplace(self, x, left, right):
        if any(type(t) is not torch.Tensor for t in (x, left, right)):
            x += left * right
            return x
        return self.fusion(3, lambda: x + left * right, x,
                           _broadcast_operand(x, left), _broadcast_operand(x, right), inplace=True)

    def scale_shift(self, x, scale, shift):
        return self.fusion(4, lambda: x * (1 + scale) + shift, x,
                           _broadcast_operand(x, scale), _broadcast_operand(x, shift))

    def scale_shift_addcmul(self, x, scale, shift):
        return self.fusion(6, lambda: torch.addcmul(x, x, scale).add_(shift), x,
                           _broadcast_operand(x, scale), _broadcast_operand(x, shift))

    def addcmul_mod(self, shift, x, scale):
        return self.fusion(2, lambda: torch.addcmul(shift, x, 1 + scale), x,
                           _broadcast_operand(x, scale), _broadcast_operand(x, shift))

    def wan_modulate(self, native, repeat, management, x, norm, shift, scale):
        # Preserve ComfyUI's native large-tensor AdaLN kernel.
        if (type(x) is not torch.Tensor or management.in_training
                or (x.is_cuda and x.numel() >= 16 * 1024 * 1024)):
            return native(x, norm, shift, scale)
        shift, scale = repeat(shift, x), repeat(scale, x)
        return self.addcmul_mod(shift, norm(x), scale)

    def cosmos_mod(self, x, scale, shift):
        def native():
            return x * (1 + scale) + shift

        if (any(type(t) is not torch.Tensor for t in (x, scale, shift))
                or x.ndim != 5 or not x.is_contiguous() or any(n == 0 for n in x.shape)):
            return native()
        b, t, h, w, d = x.shape
        if any(v.ndim != 5 or v.shape[-3:] != (1, 1, d)
               or v.shape[0] not in (1, b) or v.shape[1] not in (1, t)
               for v in (scale, shift)):
            return native()
        try:
            # Views only: do not expand video-sized modulation buffers.
            flat = x.view(b * t, h * w, d)
            gain = scale.expand(b, t, 1, 1, d).view(b * t, 1, d)
            bias = shift.expand(b, t, 1, 1, d).view(b * t, 1, d)
        except RuntimeError:
            return native()
        return self.fusion(4, lambda: native().view(flat.shape), flat, gain, bias).view(x.shape)


def specs(cls, method, variants, dependencies=()):
    if not isinstance(cls, type):
        return []
    original = getattr(cls, method, None)
    source = _verified_source(original, cls.__module__)
    if source is None:
        return []
    adapter = variants.get(_fingerprint(source))
    if not inspect.isfunction(adapter):
        return []
    captured = {}
    for name, hashes in dependencies:
        dep = original.__globals__.get(name)
        dep_source = _verified_source(dep, cls.__module__)
        if dep_source is None or _fingerprint(dep_source) not in hashes:
            return []
        captured[name] = (dep, dep.__code__)
    try:
        signature = inspect.signature(original, follow_wrapped=False)
        params = tuple(signature.parameters.values())
        adapted = tuple(inspect.signature(adapter).parameters.values())
        if (not params or len(adapted) != len(params) + 2
                or any(p.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD
                       for p in adapted[:3])
                or any((a.name, a.kind) != (b.name, b.kind)
                       for a, b in zip(params[1:], adapted[3:]))):
            return []
    except (TypeError, ValueError):
        return []
    code = original.__code__
    defaults = original.__defaults__
    kwdefaults = original.__kwdefaults__
    kwvalues = dict(kwdefaults or {})

    def optimized(block, fusion, native, *args, **kwargs):
        # Keep the original defaults and live globals; fall back on changes.
        if (native is not original or original.__code__ is not code
                or original.__defaults__ is not defaults
                or original.__kwdefaults__ is not kwdefaults
                or set(original.__kwdefaults__ or {}) != set(kwvalues)
                or any(original.__kwdefaults__[k] is not val for k, val in kwvalues.items())
                or any(original.__globals__.get(name) is not dep or dep.__code__ is not dep_code
                       for name, (dep, dep_code) in captured.items())):
            return native(block, *args, **kwargs)
        try:
            bound = signature.bind(block, *args, **kwargs)
        except TypeError:
            return native(block, *args, **kwargs)
        bound.apply_defaults()
        return adapter(Ops(fusion), original.__globals__, *bound.args, **bound.kwargs)

    return [(cls, method, _source_digest(source), optimized)]
