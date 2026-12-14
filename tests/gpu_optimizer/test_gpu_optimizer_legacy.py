from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
NODE_DIR = ROOT / "nodes" if (ROOT / "nodes" / "GPUOptimizer.py").is_file() else ROOT
import sys, types, unittest, importlib.util, copy
from unittest.mock import patch, MagicMock
import torch
sys.path.insert(0, str(NODE_DIR))
import GPUOptimizer as g

class Model:
    def __init__(self):
        self.load_device = torch.device('cuda:0')
        self.model_options = {'transformer_options': {}}
        self.wrappers = {}
        self.model = torch.nn.Module()
        self.model.diffusion_model = torch.nn.Module()
        self.model.diffusion_model.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)])
        self.dynamic = False

    def clone(self):
        m = copy.copy(self)
        m.model_options = {**self.model_options, 'transformer_options': dict(self.model_options['transformer_options'])}
        m.wrappers = {k: {n: list(v) for n, v in d.items()} for k, d in self.wrappers.items()}
        return m

    def get_wrappers(self, k, n):
        return self.wrappers.get(k, {}).get(n, [])

    def add_wrapper_with_key(self, k, n, fn):
        self.wrappers.setdefault(k, {}).setdefault(n, []).append(fn)

    def remove_wrappers_with_key(self, k, n):
        self.wrappers.get(k, {}).pop(n, None)

    def is_dynamic(self):
        return self.dynamic

    def get_model_object(self, k):
        return getattr(self.model, k)

    def get_additional_models_with_key(self, k):
        return []

core = types.ModuleType('comfy.ldm.modules.attention')
def attention_basic(q, k, v, heads, **kw):
    return q.clone()


def attention_pytorch(q, k, v, heads, **kw):
    return q.clone()


def attention_flash(q, k, v, heads, **kw):
    return q + 1


def attention_sage(q, k, v, heads, **kw):
    return q + 2


def get_attn_precision(p, d):
    return p


for fn in (attention_basic, attention_pytorch, attention_flash, attention_sage, get_attn_precision):
    fn.__module__ = core.__name__
    setattr(core, fn.__name__, fn)

core.get_attention_function = lambda k, d=None: {'pytorch': core.attention_pytorch, 'flash': core.attention_flash, 'sage': core.attention_sage}.get(k, d)
comfy = types.ModuleType('comfy')
comfy.__path__ = []
pe = types.ModuleType('comfy.patcher_extension')
pe.WrappersMP = types.SimpleNamespace(SAMPLER_SAMPLE='sample', APPLY_MODEL='apply')
ldm = types.ModuleType('comfy.ldm')
ldm.__path__ = []
modules = types.ModuleType('comfy.ldm.modules')
modules.__path__ = []
modules.attention = core
fake_modules = {'comfy': comfy, 'comfy.patcher_extension': pe, 'comfy.ldm': ldm, 'comfy.ldm.modules': modules, 'comfy.ldm.modules.attention': core}

def preview_fixture():
    mod = types.ModuleType('latent_preview')

    class LatentPreviewer:
        def decode_latent_to_preview_image(self, preview_format, x0):
            return self.decode(x0)

    def prepare_callback(pbar, previewer, x0_output_dict):
        preview_format = "JPEG"

        def callback(step, x0, x, total_steps):
            if x0_output_dict is not None:
                x0_output_dict["x0"] = x0
            preview_bytes = None
            if previewer:
                if x0.is_nested:
                    x0 = x0.tensors[0]
                preview_bytes = previewer.decode_latent_to_preview_image(preview_format, x0)
            pbar.update_absolute(step + 1, total_steps, preview_bytes)

        # Match the simulated ComfyUI callback identity without dynamic source loading.
        callback.__module__ = mod.__name__
        callback.__qualname__ = 'prepare_callback.<locals>.callback'
        return callback

    LatentPreviewer.__module__ = mod.__name__
    LatentPreviewer.__qualname__ = 'LatentPreviewer'
    decoder = LatentPreviewer.decode_latent_to_preview_image
    decoder.__module__ = mod.__name__
    decoder.__qualname__ = 'LatentPreviewer.decode_latent_to_preview_image'
    prepare_callback.__module__ = mod.__name__
    prepare_callback.__qualname__ = 'prepare_callback'
    mod.LatentPreviewer = LatentPreviewer
    mod.prepare_callback = prepare_callback
    return mod


class GPUOptimizerTests(unittest.TestCase):
    def setUp(self):
        self.patches = [patch.object(g.compute, '_capturing', return_value=False), patch.dict(sys.modules, fake_modules), patch.object(torch.cuda, 'is_available', return_value=True), patch.object(torch.cuda, 'get_device_capability', return_value=(8, 6)), patch.object(g.runtime, '_info', return_value='mock GPU')]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)
        self.m = Model()
        self.node = g.GPUOptimizer()
        self.x = torch.ones(1, 2, 64, dtype=torch.float16)

    def config(self, **kw):
        return self.node.patch(self.m, **kw)[0]

    def dispatch(self,mode):
        return g.compute._Attention(core, mode, torch.device('cuda:0'), {k: core.get_attention_function(k) for k in ('pytorch', 'flash', 'sage')})

    def test_auto_fusion_optimize(self):
        fusion = object()
        with patch.object(g.compute, '_fusion_setup', return_value=(fusion, 'fusion=H3 modulation (50 blocks)')) as setup:
            model, status = self.node.patch(self.m)
        setup.assert_called_once_with(model, torch.device('cuda:0'))
        self.assertIs(model.get_wrappers('sample', g.compute._TAG)[0].fusion, fusion)
        self.assertIn('fusion=H3 modulation', status)

    def test_monitor_automatically_enables_telemetry(self):
        with patch.object(g.compute, '_fusion_setup') as setup:
            model = self.config(mode='Monitor')
        setup.assert_not_called()
        settings = model.get_wrappers('sample', g.compute._TAG)[0].settings
        self.assertTrue(settings.telemetry)
        self.assertNotIn('temperature_limit', settings._fields)

    def test_optional_telemetry_and_legacy_temperature(self):
        m = self.config(collect_telemetry=True, power_temperature_limit_c=75)
        cfg = m.get_wrappers('sample', g.compute._TAG)[0].settings
        self.assertTrue(cfg.telemetry)
        self.assertFalse(self.config().get_wrappers('sample', g.compute._TAG)[0].settings.telemetry)
        for value in (59, 83, True, 75.5):
            with self.subTest(value=value):
                settings = self.config(power_temperature_limit_c=value).get_wrappers('sample', g.compute._TAG)[0].settings
                self.assertFalse(settings.telemetry)

    def test_legacy_power_settings_are_ignored(self):
        for mode in ('Optimize', 'Monitor'):
            with self.subTest(mode=mode):
                model = self.config(mode=mode, power_headroom_percent=10,
                                    power_temperature_limit_c=75)
                settings = model.get_wrappers('sample', g.compute._TAG)[0].settings
                self.assertEqual(settings.telemetry, mode == 'Monitor')
                self.assertNotIn('power_headroom', settings._fields)
                self.assertNotIn('temperature_limit', settings._fields)

    def test_migration_check_without_telemetry(self):
        with patch.object(g.runtime, '_warn_pending_power_recovery') as warn:
            model = self.config(collect_telemetry=False)
        warn.assert_called_once_with()
        self.assertFalse(model.get_wrappers('sample', g.compute._TAG)[0].settings.telemetry)

    def test_migration_warning_in_status_and_ui(self):
        message = 'Legacy power recovery record. Verify with nvidia-smi.'
        with patch.object(g.runtime, '_warn_pending_power_recovery', return_value=message):
            for mode in ('Optimize', 'Monitor'):
                with self.subTest(mode=mode):
                    result = self.node.execute(self.m, mode=mode)
                    status = result['result'][1]
                    self.assertIn('WARNING: ' + message, status)
                    self.assertEqual(result['ui']['gpu_optimizer_status'], [status])

    def test_migration_warning_on_early_return(self):
        message = 'Legacy power recovery record. Verify with nvidia-smi.'
        with patch.object(g.runtime, '_warn_pending_power_recovery', return_value=message):
            with patch.object(g.runtime, '_device', return_value=None):
                _, status = self.node.patch(self.m)
                self.assertIn('WARNING: ' + message, status)
                _, status = self.node.patch(self.m, dry_run=True)
                self.assertIn('WARNING: ' + message, status)
            _, status = self.node.patch(object())
            self.assertIn('unsupported model patcher', status)
            self.assertIn('WARNING: ' + message, status)

    def test_no_migration_warning_in_normal_status(self):
        with patch.object(g.runtime, '_warn_pending_power_recovery', return_value=''):
            _, status = self.node.patch(self.m, mode='Monitor')
        self.assertNotIn('WARNING:', status)

    def test_dry_run_does_not_patch_model(self):
        with patch.object(self.m, 'clone') as clone, patch.object(g.compute, '_fusion_setup') as fusion, patch.object(g.compute, '_attention_setup') as attention, patch.object(g.compute, '_compile_setup') as compiler, patch.object(g.runtime, '_NVMLSession') as nvml:
            result, status = self.node.patch(self.m, dry_run=True, power_headroom_percent=10)
        self.assertIs(result, self.m)
        self.assertIn('Dry run', status)
        self.assertIn('kernels not tested', status)
        self.assertIn('board power unchanged', status)
        for mock in (clone, fusion, attention, compiler, nvml):
            mock.assert_not_called()
        self.assertFalse(self.m.wrappers)

    def test_removed_parameters(self):
        for name, value in (('telemetry', True), ('temperature_limit', 78), ('kernel_fusion', 'Off')):
            with self.subTest(name=name), self.assertRaises(TypeError):
                self.config(**{name: value})
        with self.assertRaises(ValueError):
            self.config(mode='Off')

    def test_auto_fusion_unsupported_model(self):
        with patch.object(g.compute, '_fusion_setup', return_value=(None, 'fusion=model unsupported')):
            model, status = self.node.patch(self.m)
        self.assertIn('fusion=model unsupported', status)
        self.assertIsNone(model.get_wrappers('sample', g.compute._TAG)[0].fusion)

    def test_registration(self):
        self.assertIs(g.NODE_CLASS_MAPPINGS['GPUOptimizer'], g.GPUOptimizer)

    def test_input_order(self):
        self.assertEqual(list(self.node.INPUT_TYPES()['optional']), ['power_headroom_percent', 'precise_timing', 'attention_backend', 'compile_mode', 'collect_telemetry', 'power_temperature_limit_c', 'dry_run', 'runtime_profile', 'gemm_optimization', 'memory_scheduling'])

    def test_model_clone(self):
        m = self.config()
        self.assertIsNot(m, self.m)
        self.assertNotIn(g.compute._OVERRIDE, self.m.model_options['transformer_options'])
        self.assertEqual(len(m.get_wrappers('sample', g.compute._TAG)), 1)

    def test_existing_attention(self):
        old = object()
        self.m.model_options['transformer_options'][g.compute._OVERRIDE] = old
        self.assertIs(self.config().model_options['transformer_options'][g.compute._OVERRIDE], old)

    def test_repeat_and_monitor(self):
        m = self.config()
        m.add_wrapper_with_key('sample', 'other', lambda: None)
        m2 = self.node.patch(m)[0]
        self.assertEqual(len(m2.get_wrappers('sample', g.compute._TAG)), 1)
        m3 = self.node.patch(m2, mode='Monitor')[0]
        wrappers = m3.get_wrappers('sample', g.compute._TAG)
        self.assertEqual(len(wrappers), 1)
        self.assertIsNone(wrappers[0].fusion)
        self.assertTrue(m3.get_wrappers('sample', 'other'))
        self.assertNotIn(g.compute._OVERRIDE, m3.model_options['transformer_options'])

    def test_monitor(self):
        self.assertNotIn(g.compute._OVERRIDE, self.config(mode='Monitor').model_options['transformer_options'])

    def test_cpu_passthrough(self):
        self.m.load_device = torch.device('cpu')
        self.assertIs(self.config(), self.m)

    def test_multigpu_passthrough(self):
        self.m.get_additional_models_with_key = lambda k: [object()]
        self.assertIs(self.config(), self.m)

    def test_dynamic_compile_skip(self):
        self.m.dynamic = True
        m, status = self.node.patch(self.m, compile_mode='Inductor blocks')
        self.assertIn('dynamic VRAM retained', status)
        self.assertTrue(m.dynamic)

    def test_compile_targets(self):
        self.assertEqual(g.compute._compile_targets(self.m, 'Inductor blocks'), ['diffusion_model.blocks.0', 'diffusion_model.blocks.1'])

    def test_compile_native_helper_and_ownership(self):
        pkg = types.ModuleType('comfy_api')
        pkg.__path__ = []
        helper = types.ModuleType('comfy_api.torch_helpers')
        fn = lambda executor, *args, **kwargs: executor(*args, **kwargs)
        def setup(**kw):
            self.assertEqual(kw['backend'], 'inductor')
            self.assertFalse(kw['options']['triton.cudagraphs'])
            kw['model'].add_wrapper_with_key('apply', 'torch.compile', fn)
            kw['model'].model_options[g.compute._COMPILE_OPTIONS] = {}
        helper.set_torch_compile_wrapper = setup
        with patch.dict(sys.modules,{'comfy_api':pkg,'comfy_api.torch_helpers':helper, 'torch._inductor':types.SimpleNamespace(list_options=lambda: ['triton.cudagraphs'])}),patch.object(g.compute,'_installed',return_value=True):
            m, status = self.node.patch(self.m, compile_mode='Inductor blocks')
            self.assertIn('2 target(s)', status)
            wrapper = m.get_wrappers('apply', 'torch.compile')[0]
            self.assertIs(wrapper, m.model_options[g.compute._COMPILE_OWNER])
            self.assertEqual(wrapper(lambda x: x + 1, 4), 5)
            self.assertFalse(self.node.patch(m, mode='Monitor')[0].get_wrappers('apply', 'torch.compile'))

    def test_existing_compile_preserved(self):
        self.m.add_wrapper_with_key('apply', 'torch.compile', lambda: None)
        self.assertTrue(self.config(mode='Monitor').get_wrappers('apply', 'torch.compile'))

    def test_explicit_flash_calls_native(self):
        d = self.dispatch('FlashAttention')
        with patch.object(g.compute, '_eligible', return_value=True):
            self.assertTrue(torch.equal(d(core.attention_basic, self.x, self.x, self.x, 1), self.x + 1))

    def test_explicit_sage_calls_native(self):
        d = self.dispatch('SageAttention (INT8)')
        with patch.object(g.compute, '_eligible', return_value=True):
            self.assertTrue(torch.equal(d(core.attention_basic, self.x, self.x, self.x, 1), self.x + 2))

    def test_preserve_ineligible(self):
        d = self.dispatch('FlashAttention')
        self.assertTrue(torch.equal(d(core.attention_basic, self.x, self.x, self.x, 1), self.x))

    def test_older_gpu_no_external_flash(self):
        d = self.dispatch('FlashAttention')
        d.capability = (6, 1)
        with patch.object(g.compute, '_eligible', return_value=True):
            self.assertTrue(torch.equal(d(core.attention_basic, self.x, self.x, self.x, 1), self.x))

    def test_adaptive_selects_exact_rejects_different(self):
        d = self.dispatch('Adaptive dense')
        n = [0]
        def timing(fn, device):
            n[0] += 1
            return (fn(), 10 if n[0] <= 2 else 1)
        with patch.object(g.compute,'_eligible',return_value=True),patch.object(d,'_probe_allowed',return_value=True),patch.object(g.compute,'_timed',side_effect=timing):
            out = d(core.attention_basic, self.x, self.x, self.x, 1)
            self.assertTrue(torch.equal(out, self.x))
            self.assertIs(next(iter(d.cache.values())), core.attention_pytorch)
            self.assertTrue(torch.equal(d(core.attention_basic, self.x, self.x, self.x, 1), self.x))
            self.assertEqual(n[0], 4)

    def test_adaptive_keeps_sage(self):
        d = self.dispatch('Adaptive dense')
        with patch.object(g.compute, '_eligible', return_value=True):
            self.assertTrue(torch.equal(d(core.attention_sage, self.x, self.x, self.x, 1), self.x + 2))

    def test_native_preview_x0_progress(self):
        mod = preview_fixture()
        bar = MagicMock()
        preview = mod.LatentPreviewer()
        preview.decode = MagicMock(return_value='image')
        store = {}
        callback = mod.prepare_callback(bar, preview, store)
        original = mod.LatentPreviewer.decode_latent_to_preview_image
        with patch.dict(sys.modules, {'latent_preview': mod}):
            fast = g.runtime._preview_callback(callback, 'Disabled')
            fast(0, self.x, self.x, 1)
            self.assertIs(store['x0'], self.x)
            preview.decode.assert_not_called()
            bar.update_absolute.assert_called_once_with(1, 1, None)
            self.assertIs(mod.LatentPreviewer.decode_latent_to_preview_image, original)
            callback(0, self.x, self.x, 1)
            preview.decode.assert_called_once()

    def test_preview_interval_and_final_step(self):
        mod = preview_fixture()
        bar = MagicMock()
        preview = mod.LatentPreviewer()
        preview.decode = MagicMock(return_value='image')
        store = {}
        with patch.dict(sys.modules, {'latent_preview': mod}):
            callback = g.runtime._preview_callback(mod.prepare_callback(bar, preview, store), 'Every 2 steps')
            for i in range(5):
                callback(i, torch.tensor(i), None, 5)
        self.assertEqual([c.args[0] for c in preview.decode.call_args_list], [1, 3, 4])
        self.assertEqual(bar.update_absolute.call_count, 5)
        self.assertEqual(store['x0'], 4)

    def test_preview_restores_on_exception(self):
        mod = preview_fixture()
        bar = MagicMock()
        preview = mod.LatentPreviewer()
        bar.update_absolute.side_effect = RuntimeError('cancel')
        original = mod.LatentPreviewer.decode_latent_to_preview_image
        with patch.dict(sys.modules, {'latent_preview': mod}):
            callback = g.runtime._preview_callback(mod.prepare_callback(bar, preview, {}), 'Disabled')
            with self.assertRaisesRegex(RuntimeError, 'cancel'):
                callback(0, self.x, None, 1)
        self.assertIs(mod.LatentPreviewer.decode_latent_to_preview_image, original)

    def test_preview_other_thread_unaffected(self):
        import threading
        mod = preview_fixture()
        bar = MagicMock()
        preview = mod.LatentPreviewer()
        preview.decode = MagicMock(return_value='image')
        results = []
        def progress(*args):
            thread = threading.Thread(target=lambda: results.append(preview.decode_latent_to_preview_image('JPEG', 9)))
            thread.start()
            thread.join()
        bar.update_absolute.side_effect = progress
        with patch.dict(sys.modules, {'latent_preview': mod}):
            callback = g.runtime._preview_callback(mod.prepare_callback(bar, preview, {}), 'Disabled')
            callback(0, self.x, None, 1)
        self.assertEqual(results, ['image'])
        preview.decode.assert_called_once_with(9)

    def test_preview_external_decoder_preserved(self):
        mod = preview_fixture()
        preview = mod.LatentPreviewer()
        bar = MagicMock()
        callback = mod.prepare_callback(bar, preview, {})
        mod.LatentPreviewer.decode_latent_to_preview_image = lambda *args: 'external'
        with patch.dict(sys.modules, {'latent_preview': mod}):
            self.assertIs(g.runtime._preview_callback(callback, 'Disabled'), callback)

    def test_preview_class_unchanged_during_progress(self):
        mod = preview_fixture()
        preview = mod.LatentPreviewer()
        bar = MagicMock()
        preview.decode = MagicMock(return_value='image')
        original = mod.LatentPreviewer.decode_latent_to_preview_image
        def progress(*args):
            self.assertIs(mod.LatentPreviewer.decode_latent_to_preview_image, original)
            self.assertEqual(preview.decode_latent_to_preview_image('JPEG', 9), 'image')
        bar.update_absolute.side_effect = progress
        with patch.dict(sys.modules, {'latent_preview': mod}):
            callback = g.runtime._preview_callback(mod.prepare_callback(bar, preview, None), 'Disabled')
            callback(0, self.x, None, 1)
        preview.decode.assert_called_once_with(9)

    def test_preview_unknown_source_preserved(self):
        mod = preview_fixture()
        preview = mod.LatentPreviewer()
        bar = MagicMock()
        callback = mod.prepare_callback(bar, preview, {})
        with patch.dict(sys.modules, {'latent_preview': mod}), patch.object(g.runtime.inspect, 'getsource', side_effect=OSError('source unavailable')):
            self.assertIs(g.runtime._preview_callback(callback, 'Disabled'), callback)

    def test_preview_late_external_decoder_preserved(self):
        mod = preview_fixture()
        preview = mod.LatentPreviewer()
        bar = MagicMock()
        with patch.dict(sys.modules, {'latent_preview': mod}):
            callback = g.runtime._preview_callback(mod.prepare_callback(bar, preview, {}), 'Disabled')
            external = MagicMock(return_value='external')
            with patch.object(mod.LatentPreviewer, 'decode_latent_to_preview_image', external):
                callback(0, self.x, None, 1)
            external.assert_called_once_with('JPEG', self.x)
            bar.update_absolute.assert_called_once_with(1, 1, 'external')

    def test_sampler_exact_args(self):
        cfg = g.runtime._Settings('Monitor', 'Keep', False, False)
        sampler = g.runtime._Sampler(cfg, torch.device('cuda:0'))
        call = MagicMock(return_value=self.x)
        args = (1, 2, 3, None, 5)
        self.assertIs(sampler(call, *args, seed=12), self.x)
        call.assert_called_once_with(*args, seed=12)

if __name__ == '__main__':
    unittest.main(verbosity=2)
