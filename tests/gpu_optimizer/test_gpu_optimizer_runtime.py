import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[2]
NODE_DIR = ROOT / 'nodes' if (ROOT / 'nodes' / 'GPUOptimizer.py').is_file() else ROOT
sys.path.insert(0, str(NODE_DIR))
import GPUOptimizer as g
from gpu_optimizer.fusion import kernels
if __package__:
    from .test_gpu_optimizer_legacy import Model, core
else:
    from test_gpu_optimizer_legacy import Model, core
if __package__:
    from .test_gpu_optimizer_regression import NVML
else:
    from test_gpu_optimizer_regression import NVML

DEVICE = torch.device('cuda:0')


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        for name, value in (('_eligible', True), ('_capturing', False), ('_compiling', False)):
            p = patch.object(g.compute, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)
        self.x = torch.ones(1, 2, 64, dtype=torch.float16)

    def attention(self, mode='Adaptive dense'):
        with patch.object(torch.cuda, 'get_device_capability', return_value=(8, 6)):
            return g.compute._Attention(core, mode, DEVICE, {'flash': Mock()})

    def cached(self, candidate):
        a = self.attention()
        key = g.compute._signature(core.attention_basic, self.x, self.x, self.x, 1, False, False, None)
        a.cache[key] = candidate
        return a, key

    def invoke(self, a):
        return a(core.attention_basic, self.x, self.x, self.x, 1)

    def test_cached_unsupported_kernel_evicted(self):
        candidate = Mock(side_effect=RuntimeError('No available kernel'))
        a, key = self.cached(candidate)
        self.assertTrue(torch.equal(self.invoke(a), self.x))
        self.assertIsNone(a.cache[key])
        self.invoke(a)
        candidate.assert_called_once()

    def test_cached_oom_evicted(self):
        a, key = self.cached(Mock(side_effect=torch.cuda.OutOfMemoryError('OOM')))
        self.assertTrue(torch.equal(self.invoke(a), self.x))
        self.assertIsNone(a.cache[key])

    def test_cached_shape_mismatch(self):
        a, key = self.cached(Mock(return_value=self.x[:, :1]))
        self.assertTrue(torch.equal(self.invoke(a), self.x))
        self.assertIsNone(a.cache[key])

    def test_cached_dtype_mismatch(self):
        a, key = self.cached(Mock(return_value=self.x.float()))
        self.assertTrue(torch.equal(self.invoke(a), self.x))
        self.assertIsNone(a.cache[key])

    def test_fatal_cuda_error_propagates(self):
        a, key = self.cached(Mock(side_effect=RuntimeError('CUDA illegal memory access')))
        with self.assertRaisesRegex(RuntimeError, 'illegal memory access'):
            self.invoke(a)
        self.assertIsNotNone(a.cache[key])

    def test_fatal_error_overrides_recoverable_type(self):
        error = torch.cuda.OutOfMemoryError('illegal memory access; OOM')
        self.assertFalse(g.compute._candidate_error(error))
        self.assertFalse(kernels._triton_probe_error(error))
        error = RuntimeError('No available kernel: misaligned address')
        self.assertFalse(g.compute._candidate_error(error))

    def test_unrelated_runtime_error_propagates(self):
        a, _ = self.cached(Mock(side_effect=RuntimeError('unexpected internal bug')))
        with self.assertRaisesRegex(RuntimeError, 'internal bug'):
            self.invoke(a)

    def test_capture_bypasses_cached_kernel(self):
        candidate = Mock(return_value=self.x + 1)
        a, _ = self.cached(candidate)
        with patch.object(g.compute, '_capturing', return_value=True):
            self.assertTrue(torch.equal(self.invoke(a), self.x))
        candidate.assert_not_called()

    def test_compiling_bypasses_adaptive_cache(self):
        candidate = Mock(return_value=self.x + 1)
        a, _ = self.cached(candidate)
        with patch.object(g.compute, '_compiling', return_value=True):
            self.assertTrue(torch.equal(self.invoke(a), self.x))
        candidate.assert_not_called()

    def test_explicit_unsupported_kernel(self):
        a = self.attention('FlashAttention')
        # A plain function avoids Mock's dynamic __wrapped__ attribute.
        def fail(*args, **kwargs):
            raise NotImplementedError('unsupported shape')
        a.kernels['flash'] = fail
        self.assertTrue(torch.equal(self.invoke(a), self.x))

    def test_explicit_failure_cached(self):
        a = self.attention('FlashAttention')
        calls = []
        def fail(*args, **kwargs):
            calls.append(1)
            raise NotImplementedError('unsupported shape')
        a.kernels['flash'] = fail
        self.invoke(a)
        self.invoke(a)
        self.assertEqual(len(calls), 1)
        self.assertEqual(list(a.cache.values()), [None])

    def test_explicit_oom_retries_after_cooldown(self):
        a = self.attention('FlashAttention')
        calls = []
        def fail_once(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise torch.cuda.OutOfMemoryError('OOM')
            return self.x + 1
        a.kernels['flash'] = fail_once
        with patch.object(g.compute.time, 'monotonic', return_value=100.0):
            self.assertTrue(torch.equal(self.invoke(a), self.x))
            self.assertTrue(torch.equal(self.invoke(a), self.x))
        with patch.object(g.compute.time, 'monotonic', return_value=106.0):
            self.assertTrue(torch.equal(self.invoke(a), self.x + 1))
        self.assertEqual(len(calls), 2)

    def test_telemetry_full_run_average(self):
        s = g.runtime._NVMLSession(DEVICE, g.runtime._Settings('Monitor', 'Keep', True, False))
        s.api, s.handle = NVML(temp=40), object()
        for _ in range(1024):
            s._poll()
        s.api.temp = 80
        for _ in range(1024):
            s._poll()
        self.assertEqual(s.sample_counts, [2048, 0, 0, 0])
        self.assertEqual(s.sample_totals[0] / s.sample_counts[0], 60.0)
        with self.assertLogs(g.log, level='INFO') as output:
            s.__exit__(None, None, None)
        self.assertIn('temperature: 60.0 C', ' '.join(output.output))

    def test_probe_oom_keeps_reference(self):
        a = self.attention()
        def candidate(*args, **kwargs):
            return self.x
        a.kernels['flash'] = candidate
        with patch.object(a, '_probe_allowed', return_value=True), patch.object(a, '_benchmark', side_effect=torch.cuda.OutOfMemoryError('OOM')):
            self.assertTrue(torch.equal(self.invoke(a), self.x))
        self.assertEqual(list(a.cache.values()), [None])

    def test_sampler_emits_one_info_summary_per_run(self):
        from gpu_optimizer.fusion.h3 import _H3Fusion
        from gpu_optimizer import h3_reuse
        runtime = g.runtime
        cfg = runtime._Settings('Optimize', 'Disabled', False, False)
        fusion = _H3Fusion(None, None, DEVICE)
        tuner = runtime.quantized_gemm.GemmTuner(DEVICE, type(None), None, None, owner='owner')
        policy = types.SimpleNamespace()
        policy.new_session = lambda: h3_reuse.Session(policy)
        memory = object()
        model = types.SimpleNamespace(patches_uuid='owner')
        guider = types.SimpleNamespace(model_patcher=model)
        sampler = runtime._Sampler(cfg, DEVICE, fusion, tuner, memory, policy)

        def executor(*args):
            state = runtime.residual_reuse._ACTIVE.get()
            state.reused, state.skipped, state.forwards = 2, 9, 6
            state.reasons['warmup'] = 2
            state.anchors[0] = object()
            mem = runtime.memory_scheduler._ACTIVE.get()
            mem[2:5] = [0, 6, 4854 * 1024**2]
            tuner.native_calls += 1194
            tuner.probes += 3
            fusion.calls += 1746
            fusion.row_tiled_calls += 582
            return state

        with patch.object(sampler, '_device_changed', return_value=False):
            for _ in range(2):
                with self.assertLogs('GPUOptimizer', level='DEBUG') as records:
                    state = sampler(executor, guider)
                info = [r.getMessage() for r in records.records if r.levelname == 'INFO']
                self.assertEqual(len(info), 1)
                for part in ('Sampling ', 'Fast: 2/6 reused forwards, 9 blocks skipped',
                             'Memory: 6 native, 0 pressure-limited, min 4854 MiB',
                             'GEMM: 0 tuned, 1194 native, 3 probes',
                             'H3: 1746 fused, 582 row-tiled, 0 native'):
                    self.assertIn(part, info[0])
                self.assertTrue(any('Fast native reasons: warmup=2' in r.getMessage()
                                    for r in records.records if r.levelname == 'DEBUG'))
                self.assertFalse(state.anchors)
                self.assertIsNone(runtime.residual_reuse._ACTIVE.get())
                self.assertIsNone(runtime.memory_scheduler._ACTIVE.get())
                self.assertIsNone(runtime.quantized_gemm._ACTIVE.get())
                self.assertFalse(tuner.lock.locked())

    def test_sampler_cancel_not_replayed(self):
        cfg = g.runtime._Settings('Optimize', 'Disabled', False, False)
        call = Mock(side_effect=KeyboardInterrupt())
        with self.assertRaises(KeyboardInterrupt):
            g.runtime._Sampler(cfg, DEVICE)(call, 1, 2, 3, None)
        call.assert_called_once()

    def test_sampler_changed_device_passes_through(self):
        cfg = g.runtime._Settings('Optimize', 'Disabled', True, True)
        model = types.SimpleNamespace(load_device=torch.device('cpu'))
        guider = types.SimpleNamespace(model_patcher=model)
        call = Mock(return_value=12)
        with patch.object(g.runtime, '_NVMLSession') as nvml, patch.object(torch.cuda, 'synchronize') as sync:
            self.assertEqual(g.runtime._Sampler(cfg, DEVICE)(call, guider), 12)
            nvml.assert_not_called()
            sync.assert_not_called()

    def test_sampler_exit_on_failure(self):
        cfg = g.runtime._Settings('Optimize', 'Disabled', True, False)
        events = []
        class Session:
            def __enter__(self):
                events.append('enter')
            def __exit__(self, kind, value, tb):
                events.append(kind)
        with patch.object(g.runtime, '_NVMLSession', return_value=Session()), patch.object(g.runtime, '_is_hip', return_value=False):
            call = Mock(side_effect=torch.cuda.OutOfMemoryError('OOM'))
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                g.runtime._Sampler(cfg, DEVICE)(call)
        self.assertEqual(events, ['enter', torch.cuda.OutOfMemoryError])
        call.assert_called_once()

    def test_lazy_compile_error_not_replayed(self):
        model = Model()
        package = types.ModuleType('comfy_api')
        package.__path__ = []
        helper = types.ModuleType('comfy_api.torch_helpers')
        error_type = type('CompileFailure', (RuntimeError,), {'__module__': 'torch._dynamo.exc'})
        native = Mock(side_effect=error_type('compile failed'))
        def setup(**kwargs):
            m = kwargs['model']
            m.add_wrapper_with_key('apply', g.compute._COMPILE, native)
            m.model_options[g.compute._COMPILE_OPTIONS] = {}
        helper.set_torch_compile_wrapper = setup
        with patch.dict(sys.modules, {'comfy_api': package, 'comfy_api.torch_helpers': helper, 'torch._inductor': types.SimpleNamespace(list_options=lambda: ['triton.cudagraphs'])}), patch.object(g.compute, '_installed', return_value=True):
            self.assertIn('target(s)', g.compute._compile_setup(model, 'Inductor blocks', 'apply'))
        call = Mock()
        with self.assertRaises(error_type):
            model.get_wrappers('apply', g.compute._COMPILE)[0](call, self.x)
        native.assert_called_once()
        call.assert_not_called()

    def test_missing_triton(self):
        with patch.object(g.compute, '_installed', return_value=False):
            self.assertIn('unavailable', g.compute._compile_setup(Model(), 'Inductor blocks', 'apply'))

if __name__ == '__main__':
    unittest.main()
