# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

"""Local expression adapters for fingerprinted ComfyUI methods."""

import ast
import __future__
import copy
import hashlib
import inspect

import torch

from . import _broadcast_operand, _source_digest


_OPS_NAME = '_solricks_fusion_ops'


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


def _node(source):
    try:
        return ast.parse(source, mode='eval').body
    except SyntaxError:
        body = ast.parse(source).body
        if len(body) != 1:
            raise ValueError('Expected a single statement')
        return body[0]


def _rewrite(source, edits):
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None
    fn = tree.body[0]
    if fn.decorator_list or _OPS_NAME in {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}:
        return None
    if _OPS_NAME in {n.arg for n in ast.walk(fn) if isinstance(n, ast.arg)}:
        return None
    rules = {}
    for old, new, count in edits:
        key = ast.dump(_node(old), include_attributes=False)
        if key in rules:
            return None
        rules[key] = [_node(new), count, 0]

    class Replace(ast.NodeTransformer):
        def visit(self, node):
            if isinstance(node, (ast.expr, ast.stmt)):
                rule = rules.get(ast.dump(node, include_attributes=False))
                if rule is not None:
                    rule[2] += 1
                    replacement = copy.deepcopy(rule[0])
                    ast.increment_lineno(replacement, node.lineno - 1)
                    return ast.copy_location(replacement, node)
            return super().visit(node)

    tree = Replace().visit(tree)
    if not rules or any(expected != actual for _, expected, actual in rules.values()):
        return None
    # Do not evaluate upstream annotations or defaults a second time.
    for arg in ast.walk(fn.args):
        if isinstance(arg, ast.arg):
            arg.annotation = None
    fn.returns = None
    fn.args.defaults = [ast.Constant(None) for _ in fn.args.defaults]
    fn.args.kw_defaults = [None if value is None else ast.Constant(None) for value in fn.args.kw_defaults]
    fn.args.kwonlyargs.append(ast.arg(arg=_OPS_NAME))
    fn.args.kw_defaults.append(None)
    return ast.fix_missing_locations(tree)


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
    edits = variants.get(_fingerprint(source))
    if edits is None:
        return []
    captured = {}
    for name, hashes in dependencies:
        dep = original.__globals__.get(name)
        dep_source = _verified_source(dep, cls.__module__)
        if dep_source is None or _fingerprint(dep_source) not in hashes:
            return []
        captured[name] = dep
    try:
        tree = _rewrite(source, edits)
        if tree is None:
            return []
        ast.increment_lineno(tree, original.__code__.co_firstlineno - 1)
        local = {}
        # Only the allowlisted method is compiled; its module globals stay live and unmodified.
        flags = original.__code__.co_flags & __future__.annotations.compiler_flag
        exec(compile(tree, original.__code__.co_filename, 'exec', flags=flags, dont_inherit=True),
             original.__globals__, local)
        adapted = local[original.__name__]
        adapted.__defaults__ = original.__defaults__
        adapted.__kwdefaults__ = original.__kwdefaults__
    except (SyntaxError, TypeError, ValueError, KeyError):
        return []

    def optimized(block, fusion, native, *args, **kwargs):
        if native is not original or any(original.__globals__.get(name) is not value for name, value in captured.items()):
            return native(block, *args, **kwargs)
        return adapted(block, *args, **kwargs, **{_OPS_NAME: Ops(fusion)})

    return [(cls, method, _source_digest(source), optimized)]
