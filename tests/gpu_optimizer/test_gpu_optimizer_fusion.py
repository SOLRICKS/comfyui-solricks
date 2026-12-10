import ast
import copy
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'nodes'))
import GPUOptimizer as g
from gpu_optimizer.fusion import h3, kernels


def native(h, shift, scale, segments):
    for a, b, row in segments:
        h[a:b].mul_(1.0 + scale[row].to(h.dtype)).add_(shift[row].to(h.dtype))
    return h


def reference_kernel(h, shift, scale, row):
    dtype = h.dtype
    gain = (1 + scale[row].to(dtype).float()).to(dtype).float()
    product = (h.float() * gain).to(dtype).float()
    h.copy_((product + shift[row].to(dtype).float()).to(dtype))


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device('cpu')
        self.fusion = h3._H3Fusion(native, None, self.device)
        self.fusion._launch = Mock(side_effect=reference_kernel)
        self.h = torch.randn(64, 512, dtype=torch.bfloat16)
        self.s = torch.randn(4, 512, dtype=torch.float32)
        self.c = torch.randn(4, 512, dtype=torch.float32)
        self.ctx = patch.object(h3, '_capturing', return_value=False)
        self.ctx.start()
        self.addCleanup(self.ctx.stop)

    def test_h3_stats_are_reported_as_sampler_local_deltas(self):
        self.fusion.calls = 10
        self.fusion.dispatch_reports.append(('old', 'dtype', 2.0, 1.0, 'flat'))
        before = self.fusion.stats_snapshot()
        self.fusion.calls += 2
        self.fusion.elements += 1000000
        self.fusion.indexed_calls += 1
        self.fusion.inference_row_checks += 2
        self.fusion.row_tiled_calls += 3
        self.fusion.gate_calls += 4
        self.fusion.versioned_row_maps += 5
        self.fusion.tune_seconds += 0.125
        self.fusion.dispatch_reports.append(('new', 'dtype', 1.417, 0.618, 'flat'))
        with self.assertLogs('GPUOptimizer', level='DEBUG') as records:
            summary = self.fusion.log_stats(before)
        self.assertEqual(summary, 'H3: 2 fused, 3 row-tiled, 0 native')
        self.assertTrue(all(record.levelname == 'DEBUG' for record in records.records))
        self.assertIn('2 fused segments, 1.0M elements, 0 native segments', records.output[0])
        self.assertIn('1 indexed fused segments, 2 inference validations', records.output[1])
        self.assertIn('3 row-tiled segments, 4 indexed gated residuals, 5 versioned row maps; tuning 0.125 s', records.output[2])
        self.assertIn('new dtype: 1.417 -> 0.618 ms (flat)', records.output[3])
        self.assertNotIn('old dtype', '\n'.join(records.output))

    def test_inference_validation_counter(self):
        with torch.inference_mode():
            rows = torch.arange(64) % 4
            self.fusion(self.h.clone(), self.s, self.c, [(0, 64, rows)])
            self.fusion(self.h.clone(), self.s, self.c, [(0, 64, 1)])
        self.assertEqual(self.fusion.indexed_calls, 1)
        self.assertEqual(self.fusion.inference_row_checks, 1)

    @torch.no_grad()
    def test_exact_scalar_and_indexed(self):
        rows = torch.arange(64) % 4
        for row in (2, rows):
            x = self.h.clone()
            expected = native(x.clone(), self.s, self.c, [(0, 64, row)])
            actual = self.fusion(x, self.s, self.c, [(0, 64, row)])
            self.assertIs(actual, x)
            self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(self.fusion.calls, 2)
        self.assertEqual(len(self.fusion.verified), 2)

    @torch.no_grad()
    def test_warm_probe_cache(self):
        for _ in range(3):
            self.fusion(self.h.clone(), self.s, self.c, [(0, 64, 1)])
        self.assertEqual(self.fusion._launch.call_count, 4)
        self.assertEqual(self.fusion.calls, 3)

    @torch.no_grad()
    def test_reject_mismatch(self):
        self.fusion._launch.side_effect = lambda h, *args: h.zero_()
        x = self.h.clone()
        expected = native(x.clone(), self.s, self.c, [(0, 64, 0)])
        self.assertTrue(torch.equal(self.fusion(x, self.s, self.c, [(0, 64, 0)]), expected))
        self.assertEqual(self.fusion.calls, 0)
        self.assertEqual(self.fusion._launch.call_count, 1)

    @torch.no_grad()
    def test_probe_oom_keeps_original(self):
        self.fusion._launch.side_effect = torch.cuda.OutOfMemoryError('out of memory')
        expected = native(self.h.clone(), self.s, self.c, [(0, 64, 0)])
        self.assertTrue(torch.equal(self.fusion(self.h.clone(), self.s, self.c, [(0, 64, 0)]), expected))
        self.assertEqual(self.fusion.calls, 0)

    @torch.no_grad()
    def test_fatal_error_not_replayed(self):
        self.fusion._launch.side_effect = RuntimeError('illegal memory access')
        with self.assertRaisesRegex(RuntimeError,'illegal memory access'):
            self.fusion(self.h.clone(), self.s, self.c, [(0, 64, 0)])

    @torch.no_grad()
    def test_inplace_error_not_replayed(self):
        self.fusion(self.h.clone(), self.s, self.c, [(0, 64, 0)])
        self.fusion._launch.side_effect = RuntimeError('no available kernel')
        with self.assertRaisesRegex(RuntimeError,'no available kernel'):
            self.fusion(self.h.clone(), self.s, self.c, [(0, 64, 0)])
        self.assertEqual(self.fusion.calls, 1)

    @torch.no_grad()
    def test_layout_and_small_segment_fallback(self):
        x = self.h.clone()
        segs = [(0, 8, 1), (8, 64, 2)]
        self.assertTrue(torch.equal(self.fusion(x, self.s, self.c, segs), native(self.h.clone(), self.s, self.c, segs)))
        self.assertEqual(self.fusion.snapshot(), (1, 56 * 512, 1))
        x = torch.randn(512, 64, dtype=torch.float16).T
        expected = native(x.clone(), self.s, self.c, [(0, 64, 1)])
        self.assertTrue(torch.equal(self.fusion(x, self.s, self.c, [(0, 64, 1)]), expected))
        self.assertEqual(self.fusion.calls, 1)

    @torch.no_grad()
    def test_index_validation_and_version(self):
        row = torch.zeros(64, dtype=torch.long)
        self.assertTrue(self.fusion._valid_rows(row, 64, 4))
        row[0] = 4
        self.assertFalse(self.fusion._valid_rows(row, 64, 4))
        with self.assertRaises(IndexError):
            self.fusion(self.h.clone(), self.s, self.c, [(0, 64, row)])
        self.assertEqual(self.fusion._launch.call_count, 0)

    @torch.inference_mode()
    def test_inference_row_map(self):
        row = torch.arange(64) % 4
        expected = native(self.h.clone(), self.s, self.c, [(0, 64, row)])
        self.assertTrue(torch.equal(self.fusion(self.h.clone(), self.s, self.c, [(0, 64, row)]), expected))
        self.assertEqual(self.fusion.calls, 1)

    @torch.inference_mode()
    def test_inference_row_mutation_revalidated(self):
        row = torch.zeros(64, dtype=torch.long)
        self.assertTrue(self.fusion._valid_rows(row, 64, 4))
        row[0] = 4
        self.assertFalse(self.fusion._valid_rows(row, 64, 4))
        self.assertFalse(self.fusion.row_cache)
        with self.assertRaises(IndexError):
            self.fusion(self.h.clone(), self.s, self.c, [(0, 64, row)])
        self.fusion._launch.assert_not_called()
        row[0] = -1
        self.assertTrue(self.fusion._valid_rows(row, 64, 4))

    @torch.no_grad()
    def test_unknown_triton_error_propagates(self):
        cls = type('InternalBug', (RuntimeError,), {'__module__': 'triton.runtime.errors'})
        self.fusion._launch.side_effect = cls('unexpected internal bug')
        with self.assertRaises(cls):
            self.fusion(self.h.clone(), self.s, self.c, [(0, 64, 0)])

    @torch.no_grad()
    def test_typed_triton_compiler_error_falls_back(self):
        cls = type('CompilationError', (Exception,), {'__module__': 'triton.compiler.errors'})
        module = types.SimpleNamespace(CompilationError=cls)
        self.fusion._launch.side_effect = cls('compile failed')
        with patch.dict(sys.modules, {'triton.compiler.errors': module}):
            expected = native(self.h.clone(), self.s, self.c, [(0, 64, 0)])
            self.assertTrue(torch.equal(self.fusion(self.h.clone(), self.s, self.c, [(0, 64, 0)]), expected))
        self.assertEqual(self.fusion.calls, 0)

    @torch.no_grad()
    def test_capture_preserves_native(self):
        with patch.object(h3,'_capturing',return_value=True):
            self.fusion(self.h.clone(), self.s, self.c, [(0, 64, 0)])
        self.fusion._launch.assert_not_called()

    def test_grad_enabled_uses_native(self):
        self.fusion(self.h.clone(), self.s, self.c, [(0, 64, 0)])
        self.fusion._launch.assert_not_called()


def _mod_row(vecs, row, dtype):
    return vecs[row].to(dtype)


def _mod_scale_shift(h, shift, scale, segments):
    for a, b, row in segments:
        h[a:b].mul_(1.0 + _mod_row(scale, row, h.dtype)).add_(_mod_row(shift, row, h.dtype))
    return h


def _mod_gate(x, gate, other, segments):
    for a, b, row in segments:
        x[a:b].addcmul_(other[a:b], _mod_row(gate, row, x.dtype))
    return x


class DiTBlock(torch.nn.Module):
    def norm1(self, x):
        return x.clone()

    def norm2(self, x):
        return x.clone()

    def adaln_proj(self, t):
        return t

    def attn(self, x, **kwargs):
        return x + 1

    def mlp(self, x):
        return x * 0.5

    def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
        attention = self.attn if attention is None else attention
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        h = _mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
        x = _mod_gate(x, gate_msa, attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options), mod_segments)
        h = _mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
        return _mod_gate(x, gate_mlp, self.mlp(h), mod_segments)


class MiniMaxH3Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([DiTBlock(), DiTBlock()])


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        core = types.ModuleType('comfy.ldm.minimax.model')
        self.addCleanup(setattr, MiniMaxH3Model, '__module__', MiniMaxH3Model.__module__)
        MiniMaxH3Model.__module__ = core.__name__
        for fn in (DiTBlock.forward, _mod_scale_shift, _mod_row):
            old_module = fn.__module__
            fn.__module__ = core.__name__
            self.addCleanup(setattr, fn, '__module__', old_module)
        core.__dict__.update(DiTBlock=DiTBlock, MiniMaxH3Model=MiniMaxH3Model,
                             _mod_scale_shift=_mod_scale_shift, _mod_row=_mod_row, _mod_gate=_mod_gate)
        self.core = core
        self.root = core.MiniMaxH3Model()
        class Patcher:
            def __init__(self,root):
                self.root = root
                self.object_patches = {}
                self.model_options = {'transformer_options': {g.compute._OVERRIDE: object()}}
                self.wrappers = {}

            def get_model_object(self,name):
                if name in self.object_patches:
                    return self.object_patches[name]
                obj = self.root
                for item in name.split('.')[1:]:
                    obj = getattr(obj, item)
                return obj

            def add_object_patch(self, name, value):
                self.object_patches[name] = value

            def remove_wrappers_with_key(self, *args):
                pass

            def get_wrappers(self, *args):
                return []
        self.model = Patcher(self.root)
        modules = {}
        for name in ('comfy','comfy.ldm','comfy.ldm.minimax'):
            mod = types.ModuleType(name)
            mod.__path__ = []
            modules[name] = mod
        modules['comfy.ldm.minimax'].model = core
        modules[core.__name__] = core
        self.ctx = patch.dict(sys.modules, modules)
        self.ctx.start()
        self.addCleanup(self.ctx.stop)
        self.ctx2 = patch.object(h3, '_installed', return_value=True)
        self.ctx2.start()
        self.addCleanup(self.ctx2.stop)
        self.ctx3 = patch.object(h3, '_load_modulation_kernel', return_value=object())
        self.ctx3.start()
        self.addCleanup(self.ctx3.stop)

    @torch.no_grad()
    def test_model_scoped_forward_keeps_attention(self):
        fusion, status = g.compute._fusion_setup(self.model, torch.device('cpu'))
        self.assertIn('2 blocks', status)
        fusion._launch = Mock(side_effect=reference_kernel)
        x = torch.randn(64, 512, dtype=torch.float16)
        t_emb = tuple((torch.randn(4, 512) * 0.2 for _ in range(6)))
        segments = [(0, 64, 1)]
        attn = Mock(side_effect=lambda h, **kw: h + 1)
        fn = self.model.object_patches['diffusion_model.blocks.0.forward']
        opts = self.model.model_options['transformer_options']
        ref = self.root.blocks[0](x.clone(), t_emb, segments, None, attention=lambda h, **kw: h + 1)
        with patch.object(h3, '_capturing', return_value=False):
            out = fn(x.clone(), t_emb, segments, None, transformer_options=opts, attention=attn)
            self.assertTrue(torch.equal(out, ref))
            self.assertEqual(fusion.calls, 2)
            self.assertTrue(torch.equal(fn(x.clone(), t_emb, segments, None, {}, attn), ref))
            self.assertEqual(fusion.calls, 2)
        self.assertEqual(attn.call_count, 2)
        self.assertIs(self.root.blocks[0].forward.__func__, self.core.DiTBlock.forward)

    def test_external_patch_preserved_and_off(self):
        key = 'diffusion_model.blocks.1.forward'
        external = object()
        self.model.object_patches[key] = external
        override = self.model.model_options['transformer_options'][g.compute._OVERRIDE]
        _, status = g.compute._fusion_setup(self.model, torch.device('cpu'))
        self.assertIn('1 blocks', status)
        g.compute._clear_owned(self.model, 'sample', 'apply')
        self.assertEqual(self.model.object_patches, {key: external})
        self.assertNotIn(g.compute._FUSION_MARK, self.model.model_options['transformer_options'])
        self.assertIs(self.model.model_options['transformer_options'][g.compute._OVERRIDE], override)

    def test_changed_forward_signature_retains_native(self):
        def changed(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None, extra=None):
            return x

        with patch.object(self.core.DiTBlock, 'forward', changed):
            fusion, status = g.compute._fusion_setup(self.model, torch.device('cpu'))
        self.assertIsNone(fusion)
        self.assertIn('H3 forward changed', status)
        self.assertFalse(self.model.object_patches)

    def test_replaced_modulation_retains_native(self):
        def changed(h, shift, scale, segments):
            return h

        with patch.object(self.core, '_mod_scale_shift', changed):
            fusion, status = g.compute._fusion_setup(self.model, torch.device('cpu'))
        self.assertIsNone(fusion)
        self.assertIn('H3 forward changed', status)
        self.assertFalse(self.model.object_patches)

    def test_changed_forward_body_retains_native(self):
        def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
            return x
        forward.__module__ = self.core.__name__
        with patch.object(self.core.DiTBlock, 'forward', forward):
            fusion, status = g.compute._fusion_setup(self.model, torch.device('cpu'))
        self.assertIsNone(fusion)
        self.assertIn('H3 forward changed', status)
        self.assertFalse(self.model.object_patches)

    def test_source_comments_and_docstrings_accepted(self):
        source = g.runtime.inspect.getsource(self.core.DiTBlock.forward)
        lines = source.splitlines()
        lines.insert(1, '        """Updated documentation."""')
        lines.insert(2, '        # New comment, same computation')
        real = g.runtime.inspect.getsource
        def updated(fn):
            return '\n'.join(lines) if fn is self.core.DiTBlock.forward else real(fn)
        with patch.object(g.runtime.inspect, 'getsource', side_effect=updated):
            _, status = g.compute._fusion_setup(self.model, torch.device('cpu'))
        self.assertIn('2 blocks', status)

    def test_source_unavailable_retains_native(self):
        with patch.object(g.runtime.inspect, 'getsource', side_effect=OSError('source unavailable')):
            fusion, status = g.compute._fusion_setup(self.model, torch.device('cpu'))
        self.assertIsNone(fusion)
        self.assertIn('H3 forward changed', status)
        self.assertFalse(self.model.object_patches)

    def test_unsupported_model_not_patched(self):
        self.model.root = torch.nn.Linear(2, 2)
        fusion, status = g.compute._fusion_setup(self.model, torch.device('cpu'))
        self.assertEqual(status, 'fusion=model unsupported')
        self.assertIsNone(fusion)
        self.assertFalse(self.model.object_patches)


class UpstreamCompatibilityTests(unittest.TestCase):
    def test_installed_h3_source(self):
        configured = os.environ.get('SOLRICKS_COMFY_DIR')
        comfy = Path(configured) if configured else ROOT.parent.parent
        path = comfy / 'comfy' / 'ldm' / 'minimax' / 'model.py'
        if not path.is_file():
            if configured:
                self.fail(f'H3 source not found: {path}')
            self.skipTest('Installed ComfyUI H3 source unavailable')
        tree = ast.parse(path.read_text(encoding='utf-8'))
        functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        block = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DiTBlock'), None)
        self.assertIsNotNone(block, 'ComfyUI DiTBlock missing')
        functions.update({n.name: n for n in block.body if isinstance(n, ast.FunctionDef) and n.name == 'forward'})
        model = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MiniMaxH3Model'), None)
        self.assertIsNotNone(model, 'ComfyUI MiniMaxH3Model missing')
        functions.update({n.name: n for n in model.body if isinstance(n, ast.FunctionDef) and n.name == '_run_blocks'})
        for name, expected in h3._H3_SOURCE.items():
            with self.subTest(function=name):
                self.assertIn(name, functions)
                self.assertEqual(g.runtime._source_tree(ast.unparse(functions[name])), expected,
                                 f'ComfyUI H3 {name} changed; fusion requires review')


@unittest.skipUnless(torch.cuda.is_available() and not g.runtime._is_hip() and g.compute._installed('triton'), 'NVIDIA CUDA and Triton required')
class RealTritonTests(unittest.TestCase):
    @torch.inference_mode()
    def check_dtype(self,dtype):
        device = torch.device('cuda', torch.cuda.current_device())
        kernel = kernels._load_modulation_kernel()
        fusion = h3._H3Fusion(native, kernel, device)
        rng = torch.Generator(device=device).manual_seed(7)
        h = torch.randn((103, 3072), device=device, dtype=dtype, generator=rng)
        table = torch.randn((12, 3072 * 6), device=device, dtype=torch.float32, generator=rng)
        shift, scale = table.chunk(6, dim=1)[:2]
        for row in (3,torch.arange(103,device=device)%12):
            x = h.clone()
            ref = native(h.clone(), shift, scale, [(0, len(h), row)])
            actual = fusion(x, shift, scale, [(0, len(h), row)])
            torch.cuda.synchronize(device)
            self.assertTrue(torch.equal(actual, ref))
        self.assertEqual(fusion.calls, 2, 'Triton did not pass the exact probe')

    def test_fp16(self):
        self.check_dtype(torch.float16)

    def test_bf16(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest('BF16 unavailable')
        self.check_dtype(torch.bfloat16)


if __name__ == '__main__':
    unittest.main()
