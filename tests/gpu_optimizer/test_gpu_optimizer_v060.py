# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'nodes'))
import GPUOptimizer as g
from gpu_optimizer import sparse_attention as s
from gpu_optimizer import runtime_profile as p
if __package__:
    from .test_gpu_optimizer_legacy import Model, core, fake_modules
else:
    from test_gpu_optimizer_legacy import Model, core, fake_modules


class SparseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    @torch.no_grad()
    def test_all_blocks_match_dense(self):
        generator = torch.Generator().manual_seed(17)
        q, k, v = [torch.randn(2, 3, 32, 8, generator=generator) for _ in range(3)]
        for keep in (1, 4):
            out = s._blocks(q, k, v, None, block=8, keep=keep)
            self.assertEqual(out.shape, q.shape)
            if keep == 4:
                torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v), atol=1e-6, rtol=1e-5)

    @torch.no_grad()
    def test_partial_tail_all_blocks_matches_dense(self):
        torch.manual_seed(19)
        q, k, v = [torch.randn(2, 3, 35, 8) for _ in range(3)]
        result = s._blocks(q, k, v, None, block=8, keep=5)
        torch.testing.assert_close(result, F.scaled_dot_product_attention(q, k, v), atol=1e-6, rtol=1e-5)
        self.assertEqual(result.shape, q.shape)

    @torch.no_grad()
    def test_non_aligned_sparse_selects_real_tokens(self):
        q = torch.zeros(1, 2, 2057, 64, dtype=torch.float16)
        v = torch.full_like(q, 0.75)
        self.assertTrue(s.supported(q, q, v, 2, True))
        result = s.attention(q, q, v, 2, skip_reshape=True, skip_output_reshape=True)
        self.assertTrue(torch.equal(result, v))
        self.assertEqual(result.shape, q.shape)

    @torch.no_grad()
    def test_flex_partial_key_block_metadata(self):
        try:
            from torch.nn.attention.flex_attention import BlockMask
        except ImportError:
            self.skipTest("FlexAttention API unavailable")
        import inspect
        if not {"seq_lengths", "compute_q_blocks"} <= set(inspect.signature(BlockMask.from_kv_blocks).parameters):
            self.skipTest("FlexAttention BlockMask API unavailable")
        n = 2057
        x = s._pad_tokens(torch.zeros(1, 2, n, 64, dtype=torch.float16), s.BLOCK)
        mask = s._full_block_mask(x, x, 4, BlockMask, n)
        self.assertTrue(bool((mask.kv_num_blocks + mask.full_kv_num_blocks == 5).all()))
        self.assertTrue(bool((mask.kv_num_blocks[..., -1] == 1).all()))
        self.assertTrue(bool((mask.kv_indices[..., 0] == 16).all()))
        for h in range(2):
            for i in range(17):
                count = int(mask.full_kv_num_blocks[0, h, i])
                self.assertTrue(bool((mask.full_kv_indices[0, h, i, :count] < 16).all()))
        self.assertEqual(mask.mask_mod(0, 0, 0, torch.tensor([n - 1, n])).tolist(), [True, False])

    @unittest.skipUnless(torch.cuda.is_available() and s.flex_available(), "CUDA / Triton required")
    @torch.no_grad()
    def test_cuda_flex_partial_tail(self):
        if torch.cuda.get_device_capability() < (8, 0):
            self.skipTest("SM80+ required")
        q = torch.randn(1, 2, 2057, 64, device="cuda", dtype=torch.float16)
        v = torch.full_like(q, 0.25)
        try:
            result = s.flex_quarter(q, q, v, 2, skip_reshape=True, skip_output_reshape=True)
        except NotImplementedError as error:
            self.skipTest(str(error))
        self.assertTrue(s._close(F.scaled_dot_product_attention(q, q, v), result))

    @torch.no_grad()
    def test_real_tile_reduction_and_constant_values(self):
        q = torch.randn(1, 2, 2048, 64, dtype=torch.float16)
        k = torch.randn_like(q)
        v = torch.full_like(q, 0.25)
        native = F.scaled_dot_product_attention
        calls = []
        def record(a, b, c, **kwargs):
            calls.append((a.shape[-2], b.shape[-2]))
            return native(a, b, c, **kwargs)
        with patch.object(s.F, 'scaled_dot_product_attention', side_effect=record):
            out = s.attention(q, k, v, 2, skip_reshape=True, skip_output_reshape=True)
        self.assertTrue(s._close(v, out))
        self.assertTrue(all(k_len == 512 for q_len, k_len in calls if q_len == 128))
        self.assertEqual(calls[-1], (5, 2048))

    @torch.no_grad()
    def test_flattened_layout_and_scale(self):
        q = torch.zeros(1, 2048, 64, dtype=torch.float16)
        v = torch.ones_like(q)
        out = s.attention(q, q, v, 1, scale=0.25)
        self.assertEqual(out.shape, q.shape)
        self.assertTrue(torch.equal(out, v))

    @torch.no_grad()
    def test_sparse_quality_guard_rejects_bad_sample(self):
        q = torch.zeros(1, 1, 2048, 64, dtype=torch.float16)
        v = torch.ones_like(q)
        with patch.object(s, '_blocks', return_value=q):
            with self.assertRaises(NotImplementedError):
                s.attention(q, q, v, 1, skip_reshape=True)

    @torch.no_grad()
    def test_layout_and_scratch_guard(self):
        x = torch.empty(1, 2048, 64, dtype=torch.float16)
        self.assertTrue(s.supported(x, x, x, 1, False))
        self.assertFalse(s.supported(x, x[:, :128], x, 1, False))
        self.assertFalse(s.supported(x, x, x, 0, False))
        self.assertFalse(s.supported(x[:, :1024], x[:, :1024], x[:, :1024], 1, False))
        with patch.object(s, 'SCRATCH_LIMIT', 1):
            self.assertFalse(s.supported(x, x, x, 1, False))
        with self.assertRaises(NotImplementedError):
            s.attention(x, x, x, 1, mask=torch.ones(1))

    def test_grad_and_error_validation(self):
        x = torch.ones(1, 2048, 64, dtype=torch.float16)
        with torch.enable_grad():
            self.assertFalse(s.supported(x, x, x, 1, False))
        self.assertTrue(s._close(x, x + 0.01))
        self.assertFalse(s._close(x, x + 0.2))
        y = x.clone()
        y[0, 0] = float('nan')
        self.assertFalse(s._close(x, y))

    def test_sparse_opt_in_and_external_override(self):
        model = Model()
        external = object()
        model.model_options['transformer_options'][g.compute._OVERRIDE] = external
        self.assertIn('existing model override', g.compute._attention_setup(model, s.MODE, torch.device('cuda:0')))
        self.assertIs(model.model_options['transformer_options'][g.compute._OVERRIDE], external)
        self.assertNotIn('sparse', g.compute._KERNELS['Adaptive dense'])
        model.model_options['transformer_options'].clear()
        with patch.dict(sys.modules, fake_modules), patch.object(torch.cuda, 'get_device_capability', return_value=(8, 6)):
            self.assertEqual(g.compute._attention_setup(model, s.MODE, torch.device('cuda:0')), 'attention=' + s.MODE)
        self.assertIs(model.model_options['transformer_options'][g.compute._OVERRIDE].kernels['sparse'], s.attention)

    def test_sparse_probe_quality_and_speed(self):
        device = torch.device('cuda:0')
        ref = torch.ones(1, 8, 64, dtype=torch.float16)
        def native():
            return ref
        def candidate():
            return ref + 0.01
        with patch.object(torch.cuda, 'get_device_capability', return_value=(8, 6)):
            a = g.compute._Attention(core, s.MODE, device, {})
        with patch.object(g.compute, '_timed', side_effect=lambda fn, d: (fn(), 2.0)):
            self.assertIsNone(a._benchmark(lambda fn: fn(), native, ref, (('sparse', candidate),))[0])
        times = iter((2.0, 2.0, 1.0, 1.0))
        with patch.object(g.compute, '_timed', side_effect=lambda fn, d: (fn(), next(times))):
            self.assertIs(a._benchmark(lambda fn: fn(), native, ref, (('sparse', candidate),))[0], candidate)
        with patch.object(g.compute, '_timed', side_effect=lambda fn, d: (fn(), 2.0)):
            self.assertIsNone(a._benchmark(lambda fn: fn(), native, ref, (('sparse', lambda: ref * 2),))[0])

    def test_scoped_pair_counts(self):
        x = torch.empty(1, 2, 2048, 64, dtype=torch.float16)
        with self.assertLogs('GPUOptimizer', 'DEBUG') as logs:
            with s.scope(True):
                s.record(x, 2, True)
        self.assertIn('25.24%', '\n'.join(logs.output))
        self.assertIsNone(s._active_stats.get())

    @torch.no_grad()
    def test_cached_sparse_guard_falls_back(self):
        x = torch.ones(1, 2048, 64, dtype=torch.float16)
        device = torch.device('cuda:0')
        with patch.object(torch.cuda, 'get_device_capability', return_value=(8, 6)):
            a = g.compute._Attention(core, s.MODE, device, {'sparse': s.attention})
        key = g.compute._signature(core.attention_basic, x, x, x, 1, False, False, None)
        a.cache[key] = s.attention
        with (patch.object(g.compute, '_eligible', return_value=True),
              patch.object(g.compute, '_capturing', return_value=False),
              patch.object(g.compute, '_compiling', return_value=False),
              patch.object(s, '_blocks', return_value=x.reshape(1, 1, 2048, 64) * 0)):
            result = a(core.attention_basic, x, x, x, 1)
        self.assertTrue(torch.equal(result, x))
        self.assertIsNone(a.cache[key])

    @torch.no_grad()
    def test_flex_metadata_no_dense_token_mask(self):
        try:
            from torch.nn.attention.flex_attention import BlockMask
        except ImportError:
            self.skipTest("FlexAttention API unavailable")
        import inspect
        if not {"seq_lengths", "compute_q_blocks"} <= set(inspect.signature(BlockMask.from_kv_blocks).parameters):
            self.skipTest("FlexAttention BlockMask API unavailable")
        x = torch.randn(1, 2, 2048, 64, dtype=torch.float16)
        for divisor, keep in ((4, 4), (2, 8)):
            mask = s._full_block_mask(x, x, divisor, BlockMask)
            self.assertEqual(tuple(mask.full_kv_indices.shape), (1, 2, 16, 16))
            self.assertTrue(bool((mask.full_kv_num_blocks == keep).all()))
            chosen = mask.full_kv_indices[..., :keep]
            self.assertTrue(torch.equal(chosen[..., 0], torch.arange(16).expand(1, 2, -1)))
            self.assertTrue(bool((chosen.sort(dim=-1).values.diff(dim=-1) != 0).all()))
            self.assertEqual(int(mask.kv_num_blocks.sum()), 0)

    @unittest.skipUnless(torch.cuda.is_available() and s.flex_available(), 'CUDA / Triton required')
    @torch.no_grad()
    def test_cuda_flex_sparse(self):
        if torch.cuda.get_device_capability() < (8, 0):
            self.skipTest('SM80+ required')
        x = torch.randn(1, 2, 2048, 64, device='cuda', dtype=torch.float16)
        v = torch.full_like(x, 0.25)
        try:
            result = s.flex_quarter(x, x, v, 2, skip_reshape=True, skip_output_reshape=True)
        except NotImplementedError as error:
            self.skipTest(str(error))
        self.assertTrue(s._close(F.scaled_dot_product_attention(x, x, v), result))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    @torch.no_grad()
    def test_cuda_sparse_sdpa(self):
        x = torch.randn(1, 2, 2048, 64, device='cuda', dtype=torch.float16)
        v = torch.full_like(x, 0.25)
        result = s.attention(x, x, v, 2, skip_reshape=True, skip_output_reshape=True)
        self.assertTrue(s._close(F.scaled_dot_product_attention(x, x, v), result))


class ProfilerTests(unittest.TestCase):
    def test_disabled_has_no_overhead_from_profiler(self):
        with patch.object(torch.profiler, 'profile') as make:
            with p.scope(False):
                pass
        make.assert_not_called()

    def test_category_and_report(self):
        events = [types.SimpleNamespace(name='ampere_gemm', device_type='CUDA', device_time_total=5000),
                  types.SimpleNamespace(name='cudaLaunchKernel', device_type='CPU', self_cpu_time_total=250),
                  types.SimpleNamespace(name='Memcpy HtoD', device_type='CUDA', device_time_total=1000)]
        prof = Mock()
        prof.events.return_value = events
        with self.assertLogs('GPUOptimizer', 'INFO') as logs:
            p.report(prof)
        text = '\n'.join(logs.output)
        self.assertIn('GEMM / linear=5.00 ms', text)
        self.assertIn('transfer / copy=1.00 ms', text)
        self.assertIn('self time: 0.25 ms', text)

    def test_profiler_failure_does_not_replay_sampler(self):
        prof = Mock()
        prof.stop.side_effect = RuntimeError('report failure')
        with patch.object(torch.profiler, 'profile', return_value=prof), self.assertLogs('GPUOptimizer', 'ERROR'):
            with self.assertRaisesRegex(ValueError, 'sampling'):
                with p.scope(True):
                    raise ValueError('sampling')
        prof.start.assert_called_once()
        prof.stop.assert_called_once()
        self.assertFalse(p._lock.locked())

    def test_nested_profile_skips(self):
        prof = Mock()
        with patch.object(torch.profiler, 'profile', return_value=prof), patch.object(p, 'report'):
            with p.scope(True):
                with p.scope(True):
                    pass
        prof.start.assert_called_once()
        prof.stop.assert_called_once()


if __name__ == '__main__':
    unittest.main()
