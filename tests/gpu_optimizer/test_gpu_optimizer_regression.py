from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
NODE_DIR = ROOT / "nodes" if (ROOT / "nodes" / "GPUOptimizer.py").is_file() else ROOT
import copy, sys, types, unittest, uuid
from unittest.mock import patch, Mock
import torch
sys.path.insert(0, str(NODE_DIR))
import GPUOptimizer as g
D = torch.device('cuda:0')
class FakeError(Exception):
    pass
class NVML:
    NVMLError = FakeError
    NVML_TEMPERATURE_GPU = 0

    def __init__(self,current=350000,default=350000,maximum=400000,temp=60):
        self.current = current
        self.default = default
        self.maximum = maximum
        self.temp = temp
        self.writes = []
        self.rounded = False
        self.fail_restore = False

    def nvmlDeviceGetTemperature(self, h, k):
        return self.temp

    def nvmlDeviceGetPowerManagementLimit(self, h):
        return self.current

    def nvmlDeviceGetPowerManagementDefaultLimit(self, h):
        return self.default

    def nvmlDeviceGetPowerManagementLimitConstraints(self, h):
        return (100000, self.maximum)

    def nvmlDeviceSetPowerManagementLimit(self,h,v):
        self.writes.append(v)
        if self.fail_restore and v == 350000:
            raise FakeError('restore failure')
        self.current = v - 1000 if self.rounded and v > 350000 else v
class Model:
    load_device = D

    def __init__(self):
        self.model_options = {'transformer_options': {}}
        self.wrappers = {}
        self.model = object()

    def clone(self):
        m = Model()
        m.model_options = copy.deepcopy(self.model_options)
        m.wrappers = {k: {x: list(y) for x, y in v.items()} for k, v in self.wrappers.items()}
        return m

    def get_wrappers(self, k, key):
        return self.wrappers.get(k, {}).get(key, [])

    def add_wrapper_with_key(self, k, key, w):
        self.wrappers.setdefault(k, {}).setdefault(key, []).append(w)

    def remove_wrappers_with_key(self, k, key):
        self.wrappers.get(k, {}).pop(key, None)

    def is_dynamic(self):
        return False
fake_comfy = types.ModuleType('comfy')
fake_ext = types.ModuleType('comfy.patcher_extension')
fake_ext.WrappersMP = types.SimpleNamespace(SAMPLER_SAMPLE='sample', APPLY_MODEL='apply')
class Tests(unittest.TestCase):
    def setUp(self):
        capture = patch.object(g.compute, '_capturing', return_value=False)
        capture.start()
        self.addCleanup(capture.stop)

    def test_uuid_raw(self):
        u = uuid.UUID('beff80a0-8231-4bf8-9d0c-1b4e23f8feab')
        self.assertEqual(g.runtime._nvml_uuid(u.bytes), 'GPU-' + str(u))

    def test_uuid_text(self):
        u = uuid.uuid4()
        self.assertEqual(g.runtime._nvml_uuid(('GPU-' + str(u)).encode()), 'GPU-' + str(u))
        self.assertEqual(g.runtime._nvml_uuid(u), 'GPU-' + str(u))

    def test_uuid_mig(self):
        self.assertIsNone(g.runtime._nvml_uuid('MIG-' + str(uuid.uuid4())))

    def test_uuid_invalid(self):
        with self.assertRaises(ValueError):
            g.runtime._nvml_uuid('bogus')

    def test_close_fp16(self):
        a = torch.ones(100, dtype=torch.float16)
        b = a.clone()
        b[0:20] += 0.0009765625
        self.assertTrue(g.compute._equivalent(a, b))
        self.assertFalse(torch.equal(a, b))

    def test_close_bf16(self):
        a = torch.ones(100, dtype=torch.bfloat16)
        b = a.clone()
        b[:20] += 0.0078125
        self.assertTrue(g.compute._equivalent(a, b))

    def test_rms_reject(self):
        a = torch.ones(100, dtype=torch.float16)
        b = a + 0.004
        self.assertTrue(torch.allclose(a, b, rtol=0.005, atol=0.002))
        self.assertFalse(g.compute._equivalent(a, b))

    def test_pointwise_reject(self):
        a = torch.ones(10000, dtype=torch.float16)
        b = a.clone()
        b[0] += 0.1
        self.assertFalse(g.compute._equivalent(a, b))

    def test_nonfinite(self):
        a = torch.tensor([float('inf')], dtype=torch.float16)
        self.assertFalse(g.compute._equivalent(a, a))

    def test_shape_dtype(self):
        a = torch.ones(3, dtype=torch.float16)
        self.assertFalse(g.compute._equivalent(a, a.float()))
        self.assertFalse(g.compute._equivalent(a, a[:2]))

    def test_deepcopy(self):
        core = types.ModuleType('core')
        with patch.object(torch.cuda,'get_device_capability',return_value=(8,6)):
            a = g.compute._Attention(core, 'Adaptive dense', D, {'flash': lambda: None})
            a.cache['x'] = 1
            a.probes = 4
        b = copy.deepcopy({'transformer_options': {g.compute._OVERRIDE: a}})['transformer_options'][g.compute._OVERRIDE]
        self.assertIsNot(a, b)
        self.assertIsNot(a.lock, b.lock)
        self.assertIs(a.core, b.core)
        self.assertEqual(b.cache, {})
        self.assertEqual(b.probes, 0)

    def node(self,attention,compile_mode='Inductor blocks',compiled=True,hip=False,mode='Optimize'):
        m = Model()
        def setup(model,mode,kind):
            if compiled:
                model.model_options[g.compute._COMPILE_OPTIONS] = {}
            return 'compile=active' if compiled else 'compile=skipped; dynamic VRAM retained'
        with patch.dict(sys.modules,{'comfy':fake_comfy,'comfy.patcher_extension':fake_ext}),patch.object(g.runtime,'_device',return_value=D),patch.object(g.runtime,'_is_hip',return_value=hip),patch.object(g.runtime,'_info',return_value='test GPU'),patch.object(g.compute,'_compile_setup',side_effect=setup) as c,patch.object(g.compute,'_attention_setup',return_value='attention='+attention) as a:
            out, status = g.GPUOptimizer().patch(m, mode=mode, attention_backend=attention, compile_mode=compile_mode)
        return (m, out, status, c, a)

    def test_compile_sage(self):
        m, o, s, c, a = self.node('SageAttention (INT8)')
        a.assert_called_once_with(o, 'SageAttention (INT8)', D)
        self.assertIn('compile=active', s)

    def test_compile_flash(self):
        m, o, s, c, a = self.node('FlashAttention')
        a.assert_called_once_with(o, 'FlashAttention', D)

    def test_compile_adaptive_active(self):
        m, o, s, c, a = self.node('Adaptive dense')
        a.assert_not_called()
        self.assertIn('adaptive probing disabled', s)

    def test_compile_skipped_adaptive(self):
        m, o, s, c, a = self.node('Adaptive dense', compiled=False)
        a.assert_called_once_with(o, 'Adaptive dense', D)

    def test_rocm(self):
        m, o, s, c, a = self.node('FlashAttention', hip=True)
        a.assert_not_called()
        c.assert_not_called()
        self.assertEqual(len(o.get_wrappers('sample', g.compute._TAG)), 1)
        self.assertIn('ROCm', s)

    def test_rocm_device(self):
        with patch.object(torch.cuda, 'is_available', return_value=True), patch.object(g.runtime, '_is_hip', return_value=True):
            self.assertEqual(g.runtime._device(Model()), D)

    def test_rocm_nvml_skipped(self):
        with patch.object(g.runtime,'_is_hip',return_value=True),patch.object(g.runtime._NVMLSession,'_open') as op:
            with g.runtime._NVMLSession(D, g.runtime._Settings('Optimize', 'Disabled', True, False)):
                pass
            op.assert_not_called()

    def test_monitor_no_compute(self):
        m, o, s, c, a = self.node('FlashAttention', mode='Monitor')
        a.assert_not_called()
        c.assert_not_called()

    def test_owned_wrapper(self):
        m = Model()
        m.add_wrapper_with_key('sample', g.compute._TAG, object())
        m.add_wrapper_with_key('sample', 'external', object())
        g.compute._clear_owned(m, 'sample', 'apply')
        self.assertEqual(len(m.get_wrappers('sample', 'external')), 1)
        self.assertFalse(m.get_wrappers('sample', g.compute._TAG))

    def test_preview_keeps_x0(self):
        if __package__:
            from .test_gpu_optimizer_legacy import preview_fixture
        else:
            from test_gpu_optimizer_legacy import preview_fixture
        mod = preview_fixture()
        prev = mod.LatentPreviewer()
        prev.decode = Mock()
        bar = Mock()
        data = {}
        with patch.dict(sys.modules, {'latent_preview': mod}):
            q = g.runtime._preview_callback(mod.prepare_callback(bar, prev, data), 'Disabled')
            q(0, 'latent', None, 4)
        self.assertEqual(data['x0'], 'latent')
        prev.decode.assert_not_called()
        bar.update_absolute.assert_called_once_with(1, 4, None)

    def test_adaptive_dispatch_and_cache(self):
        core = types.ModuleType('core')
        ref = torch.ones((1, 2, 64), dtype=torch.float16)
        near = ref.clone()
        near[..., 0] += 0.0009765625
        def attention_pytorch(*args, **kwargs):
            return ref
        attention_pytorch.__module__ = core.__name__
        def flash(*args, **kwargs):
            return near
        with patch.object(torch.cuda,'get_device_capability',return_value=(8,6)):
            a = g.compute._Attention(core, 'Adaptive dense', D, {'flash': flash})
        with patch.object(g.compute,'_eligible',return_value=True),patch.object(a,'_probe_allowed',return_value=True),patch.object(g.compute,'_timed',side_effect=lambda fn,device:(fn(),2.0 if fn() is ref else 1.0)):
            first = a(attention_pytorch, ref, ref, ref, 1)
            second = a(attention_pytorch, ref, ref, ref, 1)
        self.assertIs(first, ref)
        self.assertIs(second, near)
        self.assertEqual(a.probes, 1)

    def test_adaptive_reject_candidate(self):
        core = types.ModuleType('core')
        ref = torch.ones((1, 2, 64), dtype=torch.float16)
        def attention_pytorch(*args, **kwargs):
            return ref
        attention_pytorch.__module__ = core.__name__
        def flash(*args, **kwargs):
            return ref + 0.1
        with patch.object(torch.cuda,'get_device_capability',return_value=(8,6)):
            a = g.compute._Attention(core, 'Adaptive dense', D, {'flash': flash})
        with patch.object(g.compute,'_eligible',return_value=True),patch.object(a,'_probe_allowed',return_value=True),patch.object(g.compute,'_timed',side_effect=lambda fn,device:(fn(),2.0)):
            self.assertIs(a(attention_pytorch, ref, ref, ref, 1), ref)
            self.assertIs(a(attention_pytorch, ref, ref, ref, 1), ref)
        self.assertEqual(list(a.cache.values()), [None])

    def test_explicit_kernel_runs_outside_lock(self):
        core = types.ModuleType('core')
        ref = torch.ones((1, 2, 64), dtype=torch.float16)
        def attention_pytorch(*args, **kwargs):
            return ref
        attention_pytorch.__module__ = core.__name__
        output = ref + 0.1
        def sage(*args, **kwargs):
            self.assertFalse(a.lock.locked())
            return output
        with patch.object(torch.cuda,'get_device_capability',return_value=(8,6)):
            a = g.compute._Attention(core, 'SageAttention (INT8)', D, {'sage': sage})
        with patch.object(g.compute,'_eligible',return_value=True):
            self.assertIs(a(attention_pytorch, ref, ref, ref, 1), output)
if __name__ == '__main__':
    unittest.main(verbosity=2)
