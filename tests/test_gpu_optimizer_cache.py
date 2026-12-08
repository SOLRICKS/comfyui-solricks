from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
NODE_DIR = ROOT / 'nodes' if (ROOT / 'nodes' / 'GPUOptimizer.py').is_file() else ROOT
import sys, types, unittest, importlib.util
from unittest.mock import patch, Mock
import torch
sys.path.insert(0, str(NODE_DIR))
import GPUOptimizer as g
D = torch.device('cuda:0')

class Tests(unittest.TestCase):

    def setUp(self):
        capture = patch.object(g, '_capturing', return_value=False)
        capture.start()
        self.addCleanup(capture.stop)

    def attention(self):
        core = types.ModuleType('core')
        ref = torch.ones((1, 2, 64), dtype=torch.float16)
        near = ref.clone()
        near[..., 0] += 0.0009765625

        def attention_pytorch(*args, **kwargs):
            return ref
        attention_pytorch.__module__ = core.__name__

        def flash(*args, **kwargs):
            return near
        with patch.object(torch.cuda, 'get_device_capability', return_value=(8, 6)):
            a = g._Attention(core, 'Adaptive dense', D, {'flash': flash})
        return (a, attention_pytorch, ref, near)

    def test_cached_no_candidate_scan(self):
        a, original, x, near = self.attention()

        def timed(fn, device):
            value = fn()
            return (value, 2.0 if value is x else 1.0)
        with (
            patch.object(g, '_eligible', return_value=True),
            patch.object(a, '_probe_allowed', return_value=True) as allowed,
            patch.object(g, '_timed', side_effect=timed) as timer,
            patch.object(a, '_candidates', wraps=a._candidates) as candidates,
        ):
            self.assertIs(a(original, x, x, x, 1), x)
            self.assertIs(a(original, x, x, x, 1), near)
            self.assertEqual(candidates.call_count, 1)
            self.assertEqual(timer.call_count, 4)
            self.assertEqual(allowed.call_count, 1)

    def test_failed_candidate_short_circuit(self):
        a, original, x, near = self.attention()

        def timed(fn, device):
            result = fn()
            return (x + 0.1, 1.0) if result is near else (result, 2.0)
        with (
            patch.object(g, '_eligible', return_value=True),
            patch.object(a, '_probe_allowed', return_value=True),
            patch.object(g, '_timed', side_effect=timed) as timer,
        ):
            self.assertIs(a(original, x, x, x, 1), x)
            self.assertIs(a(original, x, x, x, 1), x)
            self.assertEqual(timer.call_count, 3)

    def test_default_no_nvml_session(self):
        cfg = g._Settings('Optimize', 'Disabled', False, 0, 78, False)
        runner = g._Sampler(cfg, D)
        call = Mock(return_value=42)
        with patch.object(g, '_NVMLSession') as nvml:
            self.assertEqual(runner(call, 1, 2, 3, None, 5), 42)
            nvml.assert_not_called()
            call.assert_called_once_with(1, 2, 3, None, 5)

    def test_monitor_ignores_power(self):
        cfg = g._Settings('Monitor', 'Disabled', False, 5, 78, False)
        with patch.object(g, '_NVMLSession') as nvml:
            self.assertEqual(g._Sampler(cfg, D)(lambda: 42), 42)
            nvml.assert_not_called()

    def test_rocm_no_nvml_session(self):
        cfg = g._Settings('Optimize', 'Disabled', True, 5, 78, False)
        with patch.object(g, '_is_hip', return_value=True), patch.object(g, '_NVMLSession') as nvml:
            self.assertEqual(g._Sampler(cfg, D)(lambda: 42), 42)
            nvml.assert_not_called()

    def test_no_candidates_no_probe(self):
        a, original, x, near = self.attention()
        a.kernels = {}
        with (
            patch.object(g, '_eligible', return_value=True),
            patch.object(a, '_probe_allowed') as allowed,
        ):
            self.assertIs(a(original, x, x, x, 1), x)
            allowed.assert_not_called()
            self.assertEqual(a.probes, 0)

    def test_oversize_probe_cached(self):
        a, original, x, _ = self.attention()
        with (
            patch.object(g, '_MAX_PROBE_BYTES', 1),
            patch.object(g, '_eligible', return_value=True),
            patch.object(a, '_candidates') as scan,
        ):
            for _ in range(2):
                self.assertIs(a(original, x, x, x, 1), x)
            scan.assert_not_called()
            self.assertEqual(list(a.cache.values()), [None])

    def test_no_candidate_cached(self):
        a, original, x, _ = self.attention()
        a.kernels = {}
        with (
            patch.object(g, '_eligible', return_value=True),
            patch.object(a, '_candidates', wraps=a._candidates) as scan,
        ):
            for _ in range(2):
                self.assertIs(a(original, x, x, x, 1), x)
            self.assertEqual(scan.call_count, 1)

    def test_temporary_probe_rejection_not_cached(self):
        a, original, x, _ = self.attention()
        with (
            patch.object(g, '_eligible', return_value=True),
            patch.object(a, '_probe_allowed', return_value=False) as allowed,
        ):
            for _ in range(2):
                self.assertIs(a(original, x, x, x, 1), x)
            self.assertFalse(a.cache)
            self.assertEqual(allowed.call_count, 2)

    def test_empty_tensor_rejected(self):
        x = torch.empty(0, dtype=torch.float16)
        self.assertFalse(g._equivalent(x, x))

    def test_simplified_workflow_schema(self):
        required = g.GPUOptimizer.INPUT_TYPES()['required']
        optional = g.GPUOptimizer.INPUT_TYPES()['optional']
        self.assertEqual(list(required), ['model', 'mode', 'preview'])
        self.assertEqual(required['mode'][0], ['Optimize', 'Monitor'])
        self.assertEqual(list(optional), ['power_headroom_percent', 'precise_timing', 'attention_backend', 'compile_mode', 'collect_telemetry', 'power_temperature_limit_c', 'dry_run'])
        self.assertEqual([required[x][1]['default'] for x in ('mode', 'preview')], ['Optimize', 'Disabled'])
        self.assertEqual([optional[x][1]['default'] for x in optional], [0, False, 'Adaptive dense', 'Off', False, 82, False])
        self.assertEqual(g.GPUOptimizer.RETURN_TYPES, ('MODEL', 'STRING'))
        self.assertEqual(g.GPUOptimizer.RETURN_NAMES, ('model', 'status'))
        import inspect
        self.assertEqual(list(inspect.signature(g.GPUOptimizer.patch).parameters), ['self', *required, *optional])
if __name__ == '__main__':
    unittest.main(verbosity=2)
