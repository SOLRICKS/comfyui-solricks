# Portability and failure-isolation checks for GPU Optimizer.
# These run on CPU-only machines: they exercise decision logic with mocks, not GPU kernels.
from pathlib import Path
import os, subprocess, sys, types, unittest
from unittest.mock import Mock, patch
import torch

ROOT = Path(__file__).resolve().parents[2]
NODE_DIR = ROOT / 'nodes' if (ROOT / 'nodes' / 'GPUOptimizer.py').is_file() else ROOT
sys.path.insert(0, str(NODE_DIR))
import GPUOptimizer as g
from gpu_optimizer.fusion import kernels

D = torch.device('cuda:0')


class FakePatcher:
    """Just enough ModelPatcher surface for compiler setup and wrapper ownership."""
    def __init__(self):
        self.wrappers, self.model_options, self.object_patches = {}, {}, {}

    def is_dynamic(self):
        return False

    def get_model_object(self, name):
        return None

    def get_wrappers(self, kind, key):
        return list(self.wrappers.get((kind, key), []))

    def add_wrapper_with_key(self, kind, key, fn):
        self.wrappers.setdefault((kind, key), []).append(fn)

    def remove_wrappers_with_key(self, kind, key):
        self.wrappers.pop((kind, key), None)


class Tests(unittest.TestCase):

    def test_capability_is_nvidia_sm_only(self):
        # HIP reports gfx identifiers through the same API; they must never reach SM checks.
        with patch.object(kernels, '_is_hip', return_value=True), \
             patch.object(torch.cuda, 'get_device_capability', create=True, return_value=(9, 4)) as query:
            self.assertEqual(kernels._capability(D), (0, 0))
            query.assert_not_called()
        with patch.object(kernels, '_is_hip', return_value=False), \
             patch.object(torch.cuda, 'get_device_capability', create=True, return_value=(8, 6)):
            self.assertEqual(kernels._capability(D), (8, 6))
            self.assertEqual(kernels._capability(torch.device('cpu')), (0, 0))

    def test_only_fatal_cuda_errors_propagate(self):
        self.assertFalse(kernels._triton_probe_error(RuntimeError('CUDA error: an illegal memory access was encountered')))
        self.assertFalse(kernels._triton_probe_error(RuntimeError('HIP: Memory access fault by GPU node-2')))
        # Recognized platform refusals fall back; unrecognized errors stay loud, as in the author's tests.
        self.assertTrue(kernels._triton_probe_error(NotImplementedError('kernel unavailable')))
        self.assertTrue(kernels._triton_probe_error(RuntimeError('FlashAttention only supports Ampere GPUs or newer.')))
        self.assertFalse(kernels._triton_probe_error(RuntimeError('unexpected internal bug')))

    def test_libdevice_falls_back_to_triton_math(self):
        tl = types.SimpleNamespace(math=types.SimpleNamespace(exp=lambda x: x, erf=lambda x: x))
        with patch.object(kernels.importlib, 'import_module', side_effect=ImportError('absent')):
            self.assertIs(kernels._libdevice(tl), tl.math)
            with self.assertRaises(ImportError):
                kernels._libdevice(types.SimpleNamespace(math=None))

    def test_nvml_failure_never_breaks_sampling(self):
        session = g.runtime._NVMLSession(D, g.runtime._Settings('Optimize', 'Disabled', True, False))
        with patch.object(g.runtime, '_is_hip', return_value=False), \
             patch.object(session, '_open', side_effect=TypeError('bad handle type')):
            with session:
                pass
        self.assertIsNone(session.worker)

    def test_optional_setup_failure_returns_native_model(self):
        model = Mock(name='model')
        model.clone.return_value = Mock(name='clone')
        ext = types.ModuleType('comfy.patcher_extension')
        ext.WrappersMP = types.SimpleNamespace(SAMPLER_SAMPLE='sampler', APPLY_MODEL='apply')
        comfy = types.ModuleType('comfy')
        comfy.patcher_extension = ext
        with patch.dict(sys.modules, {'comfy': comfy, 'comfy.patcher_extension': ext}), \
             patch.object(g.runtime, '_device', return_value=D), patch.object(g.runtime, '_multi_gpu', return_value=False), \
             patch.object(g.compute, '_clear_owned'), patch.object(g.runtime, '_warn_pending_power_recovery', return_value=''), \
             patch.object(g.compute, '_configure_compute', side_effect=TypeError('model API drift')):
            returned, status = g.GPUOptimizer().patch(model, mode='Optimize')
        self.assertIs(returned, model)
        self.assertIn('native model', status)
        self.assertIn('TypeError', status)

    def test_fatal_cuda_error_still_propagates_from_patch(self):
        ext = types.ModuleType('comfy.patcher_extension')
        ext.WrappersMP = types.SimpleNamespace(SAMPLER_SAMPLE='sampler', APPLY_MODEL='apply')
        comfy = types.ModuleType('comfy')
        comfy.patcher_extension = ext
        fatal = RuntimeError('CUDA error: an illegal memory access was encountered')
        with patch.dict(sys.modules, {'comfy': comfy, 'comfy.patcher_extension': ext}), \
             patch.object(g.runtime, '_device', return_value=D), patch.object(g.runtime, '_multi_gpu', return_value=False), \
             patch.object(g.compute, '_clear_owned'), patch.object(g.runtime, '_warn_pending_power_recovery', return_value=''), \
             patch.object(g.compute, '_configure_compute', side_effect=fatal):
            with self.assertRaises(RuntimeError):
                g.GPUOptimizer().patch(Mock(name='model'), mode='Optimize')

    def test_runtime_compiler_failure_still_propagates(self):
        # Replaying a partly executed compiled forward could double-apply work, so errors stay loud.
        compile_error = type('InductorError', (RuntimeError,), {'__module__': 'torch._inductor.exc'})
        model = FakePatcher()

        def set_wrapper(model, backend, keys, fullgraph, dynamic, options):
            def failing(executor, *args, **kwargs):
                raise compile_error('cl.exe not found')
            model.add_wrapper_with_key('apply', g.compute._COMPILE, failing)

        helpers = types.ModuleType('comfy_api.torch_helpers')
        helpers.set_torch_compile_wrapper = set_wrapper
        package = types.ModuleType('comfy_api')
        package.torch_helpers = helpers
        inductor = types.ModuleType('torch._inductor')
        inductor.list_options = lambda: ['triton.cudagraphs']
        with patch.dict(sys.modules, {'comfy_api': package, 'comfy_api.torch_helpers': helpers,
                                      'torch._inductor': inductor}), \
             patch.object(g.compute, '_installed', return_value=True), \
             patch.object(torch, 'compile', create=True, return_value=object()):
            status = g.compute._compile_setup(model, 'Inductor model', 'apply')
            self.assertIn('compile=Inductor model', status)
            compiled = model.get_wrappers('apply', g.compute._COMPILE)[0]
            with self.assertRaises(compile_error):
                compiled(lambda *args, **kwargs: 'native-output', 'x')

    def test_quantized_gemm_imports_without_float8_dtypes(self):
        code = ("import sys, torch\n"
                "for name in ('float8_e4m3fn', 'float8_e5m2'):\n"
                "    if hasattr(torch, name):\n"
                "        delattr(torch, name)\n"
                f"sys.path.insert(0, {str(NODE_DIR)!r})\n"
                "from gpu_optimizer import quantized_gemm\n"
                "assert quantized_gemm._FP8_FORMATS == {}, quantized_gemm._FP8_FORMATS\n")
        result = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])


if __name__ == '__main__':
    unittest.main()
