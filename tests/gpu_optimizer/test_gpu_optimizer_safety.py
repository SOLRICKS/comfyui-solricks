# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import ast
import os
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'nodes'))
import GPUOptimizer as g
if __package__:
    from .test_gpu_optimizer_legacy import core
else:
    from test_gpu_optimizer_legacy import core


class EligibilityTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device('cpu')
        self.q = torch.ones(1, 3, 64, dtype=torch.float16)
        self.k = torch.ones(1, 5, 64, dtype=torch.float16)

    def eligible(self, **changes):
        args = dict(core=core, q=self.q, k=self.k, v=self.k, heads=2, mask=None,
                    precision=None, reshape=False, kwargs={}, device=self.device)
        args.update(changes)
        return g.compute._eligible(**args)

    def test_valid_dense_and_reshaped(self):
        self.assertTrue(self.eligible())
        self.assertTrue(self.eligible(q=self.q.view(1, 3, 2, 32).transpose(1, 2),
                                      k=self.k.view(1, 5, 2, 32).transpose(1, 2),
                                      v=self.k.view(1, 5, 2, 32).transpose(1, 2), reshape=True))
        self.assertTrue(self.eligible(kwargs={'scale': 0.125, 'transformer_options': {}}))

    def test_reject_unsupported_options(self):
        for changes in ({'mask': torch.ones(1)}, {'kwargs': {'enable_gqa': True}},
                        {'kwargs': {'low_precision_attention': False}}, {'kwargs': {'unknown': 1}},
                        {'precision': torch.float32}, {'kwargs': {'scale': 0}},
                        {'kwargs': {'scale': float('nan')}}, {'core': types.SimpleNamespace()},
                        {'core': types.SimpleNamespace(get_attn_precision=lambda *_: torch.float32)}):
            with self.subTest(changes=changes):
                self.assertFalse(self.eligible(**changes))

    def test_reject_invalid_layouts_and_dtype(self):
        for changes in ({'heads': 0}, {'heads': 3}, {'q': self.q[:, :0]},
                        {'q': self.q.float()}, {'v': self.k.float()}, {'v': self.k[:, :2]},
                        {'q': self.q.expand(2, -1, -1)}, {'q': None}, {'reshape': True},
                        {'device': torch.device('cuda:0')}):
            with self.subTest(changes=changes):
                self.assertFalse(self.eligible(**changes))

    def test_transformer_read_does_not_mutate_model(self):
        model = types.SimpleNamespace(model_options={})
        self.assertEqual(g.compute._transformer(model, create=False), {})
        self.assertEqual(model.model_options, {})
        self.assertIs(g.compute._transformer(model), model.model_options['transformer_options'])


class AttentionConcurrencyTests(unittest.TestCase):
    def test_concurrent_probe_uses_native_without_duplicate_probe(self):
        device = torch.device('cpu')
        x = torch.ones(1, 2, 64, dtype=torch.float16)
        entered, release = threading.Event(), threading.Event()
        results, errors = [], []
        def candidate(*args, **kwargs):
            return x
        def benchmark(*args):
            entered.set()
            if not release.wait(5):
                raise TimeoutError('probe test timed out')
            return candidate, 2.0, 1.0, 'flash'
        with patch.object(g.compute, '_capability', return_value=(8, 6)):
            attention = g.compute._Attention(core, 'Adaptive dense', device, {'flash': candidate})
        def invoke():
            try:
                results.append(attention(core.attention_basic, x, x, x, 1))
            except BaseException as error:
                errors.append(error)
        with (patch.object(g.compute, '_compiling', return_value=False),
              patch.object(torch.cuda, 'is_available', return_value=True),
              patch.object(torch.cuda, 'get_device_properties', side_effect=ValueError('Expected a CUDA device')) as properties,
              patch.object(attention, '_probe_allowed', return_value=True),
              patch.object(attention, '_benchmark', side_effect=benchmark) as probe):
            first = threading.Thread(target=invoke, daemon=True)
            first.start()
            try:
                self.assertTrue(entered.wait(5), f'Probe did not start; worker errors: {errors!r}')
                properties.assert_not_called()
                second = threading.Thread(target=invoke, daemon=True)
                second.start()
                second.join(2)
                self.assertFalse(second.is_alive())
                self.assertEqual(len(results), 1)
                self.assertTrue(torch.equal(results[0], x))
                self.assertEqual(attention.probes, 1)
            finally:
                release.set()
                first.join(5)
            self.assertFalse(first.is_alive())
            self.assertFalse(errors)
            probe.assert_called_once()
            self.assertEqual(len(results), 2)

    def test_explicit_reads_cache_under_lock(self):
        x = torch.ones(1, 2, 64, dtype=torch.float16)
        device = torch.device('cpu')
        with patch.object(torch.cuda, 'get_device_capability', return_value=(8, 6)):
            attention = g.compute._Attention(core, 'PyTorch SDPA', device, {'pytorch': core.attention_pytorch})
        class CheckedDict(dict):
            def get(self, *args):
                if not attention.lock.locked():
                    raise AssertionError('unlocked cache read')
                return super().get(*args)
            def __contains__(self, key):
                if not attention.lock.locked():
                    raise AssertionError('unlocked cache read')
                return super().__contains__(key)
        attention.retry_after = CheckedDict()
        attention.cache = CheckedDict()
        with patch.object(g.compute, '_compiling', return_value=False), patch.object(g.compute, '_capturing', return_value=False):
            self.assertTrue(torch.equal(attention(core.attention_basic, x, x, x, 1), x))


class LegacyInputTests(unittest.TestCase):
    def test_legacy_integer_schema_has_no_range_constraints(self):
        optional = g.GPUOptimizer.INPUT_TYPES()['optional']
        for name in ('power_headroom_percent', 'power_temperature_limit_c'):
            with self.subTest(name=name):
                kind, metadata = optional[name]
                self.assertEqual(kind, 'INT')
                self.assertNotIn('min', metadata)
                self.assertNotIn('max', metadata)

    def test_out_of_range_power_values_are_ignored(self):
        node, model = g.GPUOptimizer(), object()
        with patch.object(g.runtime, '_device', return_value=None), patch.object(g.runtime, '_multi_gpu', return_value=False), patch.object(g.runtime, '_warn_pending_power_recovery', return_value=''):
            for headroom, temperature in ((-100, 999), (1000, -50), ('bad', None), (True, 75.5)):
                with self.subTest(headroom=headroom, temperature=temperature):
                    result, status = node.patch(model, power_headroom_percent=headroom,
                                                power_temperature_limit_c=temperature, dry_run=True)
                    self.assertIs(result, model)
                    self.assertIn('board power unchanged', status)


class UpstreamPreviewTests(unittest.TestCase):
    def test_installed_preview_source(self):
        configured = os.environ.get('SOLRICKS_COMFY_DIR')
        comfy = Path(configured) if configured else ROOT.parent.parent
        path = comfy / 'latent_preview.py'
        if not path.is_file():
            if configured:
                self.fail(f'Preview source not found: {path}')
            self.skipTest('Installed ComfyUI preview source unavailable')
        tree = ast.parse(path.read_text(encoding='utf-8'))
        prepare = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'prepare_callback'), None)
        self.assertIsNotNone(prepare, 'ComfyUI prepare_callback missing')
        callback = next((n for n in prepare.body if isinstance(n, ast.FunctionDef) and n.name == 'callback'), None)
        self.assertIsNotNone(callback, 'ComfyUI preview callback missing')
        self.assertEqual(g.runtime._source_tree(ast.unparse(callback)), g.runtime._PREVIEW_SOURCE,
                         'ComfyUI preview callback changed; native fallback requires review')


if __name__ == '__main__':
    unittest.main(verbosity=2)
