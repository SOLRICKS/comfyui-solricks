import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[1]
NODE_DIR = ROOT / 'nodes' if (ROOT / 'nodes' / 'GPUOptimizer.py').is_file() else ROOT
sys.path.insert(0, str(NODE_DIR))
import GPUOptimizer as g
from test_gpu_optimizer_legacy import Model, core
from test_gpu_optimizer_regression import NVML, FakeError

DEVICE = torch.device('cuda:0')


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        state = tempfile.TemporaryDirectory()
        self.addCleanup(state.cleanup)
        directory = patch.object(g, "_power_state_dir", return_value=Path(state.name))
        directory.start()
        self.addCleanup(directory.stop)
        for name, value in (('_eligible', True), ('_capturing', False), ('_compiling', False)):
            p = patch.object(g, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)
        self.x = torch.ones(1, 2, 64, dtype=torch.float16)

    def attention(self, mode='Adaptive dense'):
        with patch.object(torch.cuda, 'get_device_capability', return_value=(8, 6)):
            return g._Attention(core, mode, DEVICE, {'flash': Mock()})

    def cached(self, candidate):
        a = self.attention()
        key = g._signature(core.attention_basic, self.x, self.x, self.x, 1, False, False, None)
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
        self.assertFalse(g._candidate_error(error))
        self.assertFalse(g._triton_probe_error(error))
        error = RuntimeError('No available kernel: misaligned address')
        self.assertFalse(g._candidate_error(error))

    def test_unrelated_runtime_error_propagates(self):
        a, _ = self.cached(Mock(side_effect=RuntimeError('unexpected internal bug')))
        with self.assertRaisesRegex(RuntimeError, 'internal bug'):
            self.invoke(a)

    def test_capture_bypasses_cached_kernel(self):
        candidate = Mock(return_value=self.x + 1)
        a, _ = self.cached(candidate)
        with patch.object(g, '_capturing', return_value=True):
            self.assertTrue(torch.equal(self.invoke(a), self.x))
        candidate.assert_not_called()

    def test_compiling_bypasses_adaptive_cache(self):
        candidate = Mock(return_value=self.x + 1)
        a, _ = self.cached(candidate)
        with patch.object(g, '_compiling', return_value=True):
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
        with patch.object(g.time, 'monotonic', return_value=100.0):
            self.assertTrue(torch.equal(self.invoke(a), self.x))
            self.assertTrue(torch.equal(self.invoke(a), self.x))
        with patch.object(g.time, 'monotonic', return_value=106.0):
            self.assertTrue(torch.equal(self.invoke(a), self.x + 1))
        self.assertEqual(len(calls), 2)

    def test_telemetry_full_run_average(self):
        s = g._NVMLSession(DEVICE, g._Settings('Monitor', 'Keep', True, 0, 82, False))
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

    def test_sampler_cancel_not_replayed(self):
        cfg = g._Settings('Optimize', 'Disabled', False, 0, 78, False)
        call = Mock(side_effect=KeyboardInterrupt())
        with self.assertRaises(KeyboardInterrupt):
            g._Sampler(cfg, DEVICE)(call, 1, 2, 3, None)
        call.assert_called_once()

    def test_sampler_changed_device_passes_through(self):
        cfg = g._Settings('Optimize', 'Disabled', True, 5, 78, True)
        model = types.SimpleNamespace(load_device=torch.device('cpu'))
        guider = types.SimpleNamespace(model_patcher=model)
        call = Mock(return_value=12)
        with patch.object(g, '_NVMLSession') as nvml, patch.object(torch.cuda, 'synchronize') as sync:
            self.assertEqual(g._Sampler(cfg, DEVICE)(call, guider), 12)
            nvml.assert_not_called()
            sync.assert_not_called()

    def test_sampler_exit_on_failure(self):
        cfg = g._Settings('Optimize', 'Disabled', True, 5, 78, False)
        events = []
        class Session:
            def __enter__(self):
                events.append('enter')
            def __exit__(self, kind, value, tb):
                events.append(kind)
        with patch.object(g, '_NVMLSession', return_value=Session()), patch.object(g, '_is_hip', return_value=False):
            call = Mock(side_effect=torch.cuda.OutOfMemoryError('OOM'))
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                g._Sampler(cfg, DEVICE)(call)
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
            m.add_wrapper_with_key('apply', g._COMPILE, native)
            m.model_options[g._COMPILE_OPTIONS] = {}
        helper.set_torch_compile_wrapper = setup
        with patch.dict(sys.modules, {'comfy_api': package, 'comfy_api.torch_helpers': helper, 'torch._inductor': types.SimpleNamespace(list_options=lambda: ['triton.cudagraphs'])}), patch.object(g, '_installed', return_value=True):
            self.assertIn('target(s)', g._compile_setup(model, 'Inductor blocks', 'apply'))
        call = Mock()
        with self.assertRaises(error_type):
            model.get_wrappers('apply', g._COMPILE)[0](call, self.x)
        native.assert_called_once()
        call.assert_not_called()

    def test_missing_triton(self):
        with patch.object(g, '_installed', return_value=False):
            self.assertIn('unavailable', g._compile_setup(Model(), 'Inductor blocks', 'apply'))

    def power_session(self, api, identity='test-gpu'):
        cfg = g._Settings('Optimize', 'Disabled', False, 5, 78, False)
        session = g._NVMLSession(DEVICE, cfg)
        session.api, session.handle, session.identity = api, object(), identity
        self.addCleanup(g._POWER_BLOCKED.discard, identity)
        self.addCleanup(g.atexit.unregister, session._exit_restore)
        self.addCleanup(session.__exit__, None, None, None)
        return session

    def test_failed_restore_blocks_next_increase(self):
        api = NVML()
        s = self.power_session(api)
        s._raise_power()
        api.fail_restore = True
        s.__exit__(None, None, None)
        self.assertIn(s.identity, g._POWER_BLOCKED)
        api2 = NVML()
        s2 = self.power_session(api2)
        s2._raise_power()
        self.assertEqual(api2.writes, [])

    def test_restore_retries_transient_error(self):
        api = NVML()
        s = self.power_session(api)
        s._raise_power()
        original = api.nvmlDeviceSetPowerManagementLimit
        first = True
        def flaky(handle, value):
            nonlocal first
            if first:
                first = False
                raise FakeError('transient')
            original(handle, value)
        api.nvmlDeviceSetPowerManagementLimit = flaky
        s.__exit__(None, None, None)
        self.assertEqual(api.current, 350000)
        self.assertNotIn(s.identity, g._POWER_BLOCKED)

    def test_invalid_thermal_sensor_restores(self):
        api = NVML()
        s = self.power_session(api)
        s._raise_power()
        api.temp = float('nan')
        s._poll()
        self.assertEqual(api.current, 350000)

    def test_close_is_idempotent(self):
        api = NVML()
        s = self.power_session(api)
        s._raise_power()
        s.__exit__(None, None, None)
        s.__exit__(None, None, None)
        self.assertEqual(api.writes, [367500, 350000])
        self.assertFalse(s.locked)

    def test_nvml_missing_function_and_internal_error(self):
        api = NVML(); s = self.power_session(api)
        self.assertIsNone(s._read('missing_function'))
        api.nvmlDeviceGetTemperature = Mock(side_effect=AttributeError('internal bug'))
        with self.assertRaisesRegex(AttributeError, 'internal bug'):
            s._temperature()

    def test_missing_power_setter_never_writes(self):
        api = NVML(); s = self.power_session(api)
        api.nvmlDeviceSetPowerManagementLimit = None
        s._raise_power()
        self.assertFalse(s.locked)
        self.assertIsNone(s.recovery_file)
        self.assertEqual(api.writes, [])

    def test_unexpected_restore_error_keeps_record(self):
        api = NVML(); s = self.power_session(api)
        s._raise_power()
        api.nvmlDeviceSetPowerManagementLimit = Mock(side_effect=AttributeError('internal bug'))
        with self.assertRaisesRegex(AttributeError, 'internal bug'):
            s.__exit__(None, None, None)
        self.assertTrue(s.recovery_file.is_file())
        self.assertIn(s.identity, g._POWER_BLOCKED)
        self.assertFalse(s.locked)

    def test_invalid_power_reading(self):
        api = NVML(current=350000.0)
        s = self.power_session(api)
        s._raise_power()
        self.assertEqual(api.writes, [])


if __name__ == '__main__':
    unittest.main()
