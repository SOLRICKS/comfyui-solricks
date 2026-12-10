# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import ast
import importlib
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from torch import Tensor
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'nodes'))
from gpu_optimizer import fusion
from gpu_optimizer.fusion import flux, krea, zimage, qwen, ideogram, unet, kernels


class Gate(torch.nn.Module):
    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(8, 16)


class SiLUInplace(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_fn = torch.nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return self.gate_fn(x1).mul_(x2)


class SiLULegacy(SiLUInplace):
    def forward(self, x: Tensor) -> Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return self.gate_fn(x1) * x2


class Patcher:
    def __init__(self):
        self.root = torch.nn.Sequential(Gate())
        self.object_patches = {}

    def get_model_object(self, name):
        if name == 'diffusion_model':
            return self.root
        return self.object_patches.get(name, self.root[0].forward)

    def add_object_patch(self, name, value):
        self.object_patches[name] = value


class ImageFusionTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device('cpu')
        self.state = fusion._PointwiseFusion('test', self.device, None)
        self.x = torch.randn(32, 512, dtype=torch.float16)
        self.y = torch.randn_like(self.x)
        self.native = lambda: F.silu(self.x) * self.y
        self.capture = patch.object(kernels, '_capturing', return_value=False)
        self.capture.start()
        self.addCleanup(self.capture.stop)

    def probe(self, result, baseline=2.0, candidate=1.0):
        self.state._launch = Mock(return_value=result)
        self.state._timed = Mock(side_effect=lambda fn: (fn(), baseline if fn is self.native else candidate))
        return patch('torch.cuda.mem_get_info', return_value=(2**30, 2**31))

    @torch.no_grad()
    def test_exact_faster_candidate_cached(self):
        expected = self.native()
        with self.probe(expected.clone()):
            self.assertTrue(torch.equal(self.state(0, self.native, self.x, self.y), expected))
            self.assertTrue(torch.equal(self.state(0, self.native, self.x, self.y), expected))
        self.assertEqual(self.state.calls, 1)
        self.assertEqual(self.state.probes, 1)

    @torch.no_grad()
    def test_inexact_candidate_rejected(self):
        with self.probe(torch.zeros_like(self.x)):
            self.state(0, self.native, self.x, self.y)
            self.state(0, self.native, self.x, self.y)
        self.assertEqual(self.state.calls, 0)
        self.assertEqual(self.state._launch.call_count, 1)

    @torch.no_grad()
    def test_slow_candidate_rejected(self):
        with self.probe(self.native(), candidate=2.0):
            self.state(0, self.native, self.x, self.y)
            self.state(0, self.native, self.x, self.y)
        self.assertEqual(self.state.calls, 0)

    @torch.no_grad()
    def test_no_memory_no_probe(self):
        with patch('torch.cuda.mem_get_info', return_value=(1, 2**31)):
            self.assertTrue(torch.equal(self.state(0, self.native, self.x, self.y), self.native()))
        self.assertEqual(self.state.probes, 0)

    def test_grad_enabled_uses_native(self):
        self.assertTrue(torch.equal(self.state(0, self.native, self.x, self.y), self.native()))
        self.assertEqual(self.state.probes, 0)

    @torch.no_grad()
    def test_broadcast_modulation(self):
        x = self.x.view(1, 32, 512)
        scale = self.y[:1].view(1, 1, 512)
        shift = scale.clone()
        self.assertTrue(self.state._eligible(2, x, scale, shift))
        self.assertFalse(self.state._eligible(2, self.x, self.y[:1], self.y[:1]))
        self.assertFalse(self.state._eligible(0, x, scale, None))

    @torch.no_grad()
    def test_fatal_error_not_swallowed(self):
        with self.probe(self.native()):
            self.state(0, self.native, self.x, self.y)
            self.state._launch.side_effect = RuntimeError('illegal memory access')
            with self.assertRaisesRegex(RuntimeError, 'illegal memory access'):
                self.state(0, self.native, self.x, self.y)

    @torch.no_grad()
    def test_unsupported_kernel_falls_back(self):
        with self.probe(self.native()):
            self.state(0, self.native, self.x, self.y)
            self.state._launch.side_effect = RuntimeError('no available kernel')
            self.assertTrue(torch.equal(self.state(0, self.native, self.x, self.y), self.native()))
            self.assertFalse(any(self.state.cache.values()))

    def test_scope_and_existing_hooks(self):
        model = Patcher()
        optimized = Mock(return_value='fused')
        specs = [(Gate, 'forward', unet._GEGLU, optimized)]
        with patch.object(kernels, '_installed', return_value=True), patch.object(kernels, '_load_pointwise_kernel', return_value=None):
            state, status = fusion._setup_pointwise(model, model.root, self.device, 'U-Net', specs)
        self.assertIsNotNone(state, status)
        method = model.object_patches['diffusion_model.0.forward']
        x = torch.randn(1, 8)
        with torch.no_grad():
            self.assertTrue(torch.equal(method(x), model.root[0](x)))
            with fusion._fusion_scope(state):
                self.assertEqual(method(x), 'fused')
                handle = model.root[0].proj.register_forward_hook(lambda m, i, o: o)
                try:
                    self.assertTrue(torch.equal(method(x), model.root[0](x)))
                finally:
                    handle.remove()
            self.assertTrue(torch.equal(method(x), model.root[0](x)))
        self.assertEqual(optimized.call_count, 1)
        self.assertTrue(fusion._owned_fusion(method))

    def test_flux_source_variants_patch_once(self):
        for cls in (SiLUInplace, SiLULegacy):
            with self.subTest(variant=cls.__name__):
                model = Patcher()
                model.root = torch.nn.Sequential(cls())
                specs = [(cls, 'forward', flux._SILU, flux._silu),
                         (cls, 'forward', flux._SILU_LEGACY, flux._silu_legacy)]
                with patch.object(kernels, '_installed', return_value=True), patch.object(
                        kernels, '_load_pointwise_kernel', return_value=None):
                    state, status = fusion._setup_pointwise(model, model.root, self.device, 'FLUX', specs)
                self.assertIsNotNone(state, status)
                self.assertEqual(len(model.object_patches), 1)
                method = model.object_patches['diffusion_model.0.forward']
                x = torch.randn(2, 32, dtype=torch.float16)
                expected = model.root[0](x)
                with torch.no_grad(), fusion._fusion_scope(state):
                    self.assertTrue(torch.equal(method(x), expected))
                self.assertEqual(state.skipped, 1)

    def test_flux_missing_optional_method_keeps_inline_native(self):
        class LegacySingle(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp_act = SiLULegacy()

            def forward(self, mlp):
                return self.mlp_act(mlp)

        class LegacyPatcher(Patcher):
            def get_model_object(self, name):
                if name in self.object_patches:
                    return self.object_patches[name]
                value = self.root
                for part in name.split('.')[1:]:
                    value = getattr(value, part)
                return value

        model = LegacyPatcher()
        model.root = torch.nn.Sequential(LegacySingle())
        specs = [(SiLULegacy, 'forward', flux._SILU_LEGACY, flux._silu_legacy),
                 (LegacySingle, 'mlp_activation', flux._SINGLE, flux._single)]
        with patch.object(kernels, '_installed', return_value=True), patch.object(
                kernels, '_load_pointwise_kernel', return_value=None):
            state, status = fusion._setup_pointwise(model, model.root, self.device, 'FLUX', specs)
        self.assertIsNotNone(state, status)
        self.assertEqual(set(model.object_patches), {'diffusion_model.0.mlp_act.forward'})
        block = model.root[0]
        x = torch.randn(2, 32, dtype=torch.float16)
        expected = block(x)
        with patch.object(block.mlp_act, 'forward', model.object_patches['diffusion_model.0.mlp_act.forward']):
            with torch.no_grad(), fusion._fusion_scope(state):
                self.assertTrue(torch.equal(block(x), expected))
        self.assertFalse(hasattr(block, 'mlp_activation'))

    def test_missing_libdevice_keeps_native(self):
        model = Patcher()
        specs = [(Gate, 'forward', unet._GEGLU, Mock())]
        with patch.object(kernels, '_installed', return_value=True), patch.object(
                kernels, '_load_pointwise_kernel', side_effect=ImportError('libdevice unavailable')):
            state, status = fusion._setup_pointwise(model, model.root, self.device, 'U-Net', specs)
        self.assertIsNone(state)
        self.assertEqual(status, 'fusion=Triton unavailable')
        self.assertFalse(model.object_patches)

    def test_unknown_model_does_not_import_h3(self):
        model = Patcher()
        with patch.dict(sys.modules, {'gpu_optimizer.fusion.h3': None}):
            self.assertEqual(fusion._fusion_setup(model, self.device), (None, 'fusion=model unsupported'))

    def test_existing_patch_retained(self):
        model = Patcher()
        model.object_patches['diffusion_model.0.proj'] = object()
        with patch.object(kernels, '_installed', return_value=True):
            state, _ = fusion._setup_pointwise(model, model.root, self.device, 'U-Net', [(Gate, 'forward', unet._GEGLU, Mock())])
        self.assertIsNone(state)
        self.assertEqual(len(model.object_patches), 1)

    def test_native_fused_target_excluded(self):
        model = Patcher()
        with patch.object(kernels, '_installed', return_value=True):
            state, status = fusion._setup_pointwise(model, model.root, self.device, 'U-Net',
                                                    [(Gate, 'forward', unet._GEGLU, Mock(), lambda block: False)])
        self.assertIsNone(state)
        self.assertIn('no unmodified', status)
        self.assertFalse(model.object_patches)

    def test_source_change_rejected(self):
        model = Patcher()
        with patch.object(kernels, '_installed', return_value=True):
            state, _ = fusion._setup_pointwise(model, model.root, self.device, 'U-Net', [(Gate, 'forward', 'def forward(self, x): return x', Mock())])
        self.assertIsNone(state)
        self.assertFalse(model.object_patches)

    def test_qwen_split_uses_native(self):
        original = Mock(return_value='native')
        self.assertEqual(qwen._modulate(None, Mock(), original, self.x, self.y, 3), 'native')
        original.assert_called_once()

    def test_family_dispatch(self):
        for module, family in fusion._FAMILIES.items():
            with self.subTest(family=family, module=module):
                model = Patcher()
                model.root = type('Model', (), {'__module__': module})()
                adapter = importlib.import_module('gpu_optimizer.fusion.' + family)
                with patch.object(adapter, 'setup', return_value=(None, 'checked')) as setup:
                    self.assertEqual(fusion._fusion_setup(model, self.device), (None, 'checked'))
                    setup.assert_called_once_with(model, model.root, self.device)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(2, 8, 16)
        self.gate = torch.randn_like(self.x)
        self.run_native = Mock(side_effect=lambda op, native, *args: native())

    def test_flux_activation(self):
        block = types.SimpleNamespace(gate_fn=torch.nn.SiLU())
        x = torch.cat((self.x, self.gate), dim=-1)
        gate, value = x.chunk(2, dim=-1)
        expected = block.gate_fn(gate).mul_(value)
        actual = flux._silu(block, self.run_native, Mock(), x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.run_native.assert_called_once()

    def test_flux_yak(self):
        block = types.SimpleNamespace(act_fn=torch.nn.SiLU(), gate_proj=torch.nn.Identity(),
                                      up_proj=torch.nn.Identity(), down_proj=torch.nn.Identity())
        actual = flux._yak(block, self.run_native, Mock(), self.x)
        torch.testing.assert_close(actual, F.silu(self.x) * self.x, rtol=0, atol=0)

    def test_flux_single_stream(self):
        block = types.SimpleNamespace(yak_mlp=True, mlp_act=torch.nn.SiLU(), mlp_hidden_dim_first=32)
        x = torch.cat((self.x, self.gate), dim=-1)
        actual = flux._single(block, self.run_native, Mock(), x)
        expected = block.mlp_act(x[..., 16:]) * x[..., :16]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_krea(self):
        block = types.SimpleNamespace(gate=torch.nn.Identity(), up=torch.nn.Identity(), down=torch.nn.Identity())
        actual = krea._swiglu(block, self.run_native, Mock(), self.x)
        torch.testing.assert_close(actual, F.silu(self.x) * self.x, rtol=0, atol=0)

    def test_zimage_clamp_retained(self):
        module = types.ModuleType('comfy.ldm.lumina.model')
        module.clamp_fp16 = lambda x: torch.nan_to_num(x, nan=0.0, posinf=65504, neginf=-65504)
        x = torch.full((2, 8, 16), 65504, dtype=torch.float16)
        with patch.dict(sys.modules, {'comfy.ldm.lumina.model': module}):
            actual = zimage._gating(None, self.run_native, Mock(), x, x)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertTrue(torch.equal(actual, x))

    def test_qwen_modulation(self):
        params = torch.randn(2, 48)
        shift, scale, gate = (t.unsqueeze(1) for t in params.chunk(3, dim=-1))
        expected = torch.addcmul(shift, self.x, 1 + scale)
        actual, actual_gate = qwen._modulate(None, self.run_native, Mock(), self.x, params)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual_gate, gate, rtol=0, atol=0)

    def test_qwen_fused_projection_retained(self):
        block = types.SimpleNamespace(fused=True)
        original = Mock(return_value='native')
        self.assertEqual(qwen._swiglu(block, self.run_native, original, self.x), 'native')
        self.run_native.assert_not_called()

    def test_qwen_unfused_projection(self):
        block = types.SimpleNamespace(fused=False, gate_layer=torch.nn.Identity(),
                                      proj=torch.nn.Identity(), out=torch.nn.Identity())
        actual = qwen._swiglu(block, self.run_native, Mock(), self.x)
        torch.testing.assert_close(actual, F.silu(self.x) * self.x, rtol=0, atol=0)

    def test_unet_geglu(self):
        block = types.SimpleNamespace(proj=lambda x: torch.cat((x, self.gate), dim=-1))
        actual = unet._geglu(block, self.run_native, Mock(), self.x)
        value, gate = block.proj(self.x).chunk(2, dim=-1)
        torch.testing.assert_close(actual, value * F.gelu(gate), rtol=0, atol=0)

    def test_flux3_native_retained(self):
        root = type('Flux3', (), {'__module__': 'comfy.ldm.flux3.model'})()
        state, status = flux.setup(None, root, torch.device('cpu'))
        self.assertIsNone(state)
        self.assertIn('native kernels retained', status)


class UpstreamImageCompatibilityTests(unittest.TestCase):
    def source(self, name):
        configured = os.environ.get('SOLRICKS_COMFY_DIR')
        root = Path(configured) if configured else ROOT.parent.parent
        path = root / 'comfy' / 'ldm' / name
        if not path.is_file():
            self.skipTest(f'ComfyUI source unavailable: {name}')
        return ast.parse(path.read_text(encoding='utf-8'))

    def check(self, tree, cls, method, reference):
        body = tree.body
        if cls is not None:
            block = next((node for node in body if isinstance(node, ast.ClassDef) and node.name == cls), None)
            self.assertIsNotNone(block, f'ComfyUI class missing: {cls}')
            body = block.body
        fn = next((node for node in body if isinstance(node, ast.FunctionDef) and node.name == method), None)
        self.assertIsNotNone(fn, f'ComfyUI function missing: {cls}.{method}')
        references = (reference,) if isinstance(reference, str) else reference
        self.assertIn(fusion._source_tree(ast.unparse(fn)), tuple(fusion._source_tree(ref) for ref in references),
                      f'ComfyUI {cls}.{method} changed; adapter requires review')

    def test_flux_source(self):
        tree = self.source('flux/layers.py')
        self.check(tree, 'SiLUActivation', 'forward', (flux._SILU, flux._SILU_LEGACY))
        self.check(tree, 'YakMLP', 'forward', flux._YAK)
        self.check_flux_single_stream(tree)

    def check_flux_single_stream(self, tree):
        block = next((node for node in tree.body if isinstance(node, ast.ClassDef)
                      and node.name == 'SingleStreamBlock'), None)
        self.assertIsNotNone(block, 'ComfyUI class missing: SingleStreamBlock')
        if any(isinstance(node, ast.FunctionDef) and node.name == 'mlp_activation'
               for node in block.body):
            self.check(tree, 'SingleStreamBlock', 'mlp_activation', flux._SINGLE)
            return
        # Older FLUX blocks activate the MLP inline. Only the separate SiLU/Yak modules are patched.
        forward = next((node for node in block.body if isinstance(node, ast.FunctionDef)
                        and node.name == 'forward'), None)
        self.assertIsNotNone(forward, 'ComfyUI SingleStreamBlock.forward missing')
        inline = ast.parse('''
if self.yak_mlp:
    mlp = self.mlp_act(mlp[..., self.mlp_hidden_dim_first // 2:]) * mlp[..., :self.mlp_hidden_dim_first // 2]
else:
    mlp = self.mlp_act(mlp)
''').body[0]
        self.assertTrue(any(ast.dump(node, include_attributes=False) == ast.dump(inline, include_attributes=False)
                            for node in forward.body), 'ComfyUI inline FLUX activation changed; adapter requires review')

    def test_flux_single_stream_source_variants(self):
        legacy = ast.parse('''
class SingleStreamBlock:
    def forward(self, mlp):
        if self.yak_mlp:
            mlp = self.mlp_act(mlp[..., self.mlp_hidden_dim_first // 2:]) * mlp[..., :self.mlp_hidden_dim_first // 2]
        else:
            mlp = self.mlp_act(mlp)
        return mlp
''')
        current = ast.parse('class SingleStreamBlock:\n' + '\n'.join('    ' + line for line in flux._SINGLE.strip().splitlines()))
        for tree in (legacy, current):
            self.check_flux_single_stream(tree)
        changed = ast.parse('class SingleStreamBlock:\n    def mlp_activation(self, mlp): return mlp')
        with self.assertRaises(AssertionError):
            self.check_flux_single_stream(changed)
        changed = ast.parse('class SingleStreamBlock:\n    def forward(self, mlp): return mlp')
        with self.assertRaises(AssertionError):
            self.check_flux_single_stream(changed)

    def test_krea_source(self):
        self.check(self.source('krea2/model.py'), 'SwiGLU', 'forward', krea._SWIGLU)

    def test_zimage_source(self):
        tree = self.source('lumina/model.py')
        self.check(tree, 'FeedForward', '_forward_silu_gating', zimage._GATING)
        self.check(tree, None, 'clamp_fp16', zimage._CLAMP)

    def test_qwen_source(self):
        self.check(self.source('qwen_image/model.py'), 'QwenImageTransformerBlock', '_modulate', qwen._MODULATE)

    def test_qwen21_source(self):
        self.check(self.source('qwen_image21/model.py'), 'SwiGLUFeedForward', 'forward', qwen._SWIGLU)

    def test_ideogram_source(self):
        tree = self.source('ideogram4/model.py')
        self.assertTrue(any(isinstance(node, ast.ImportFrom) and node.module == 'comfy.ldm.lumina.model'
                            and any(name.name == 'FeedForward' and name.asname is None for name in node.names)
                            for node in tree.body), 'Ideogram no longer imports the Lumina FeedForward')
        tree = self.source('lumina/model.py')
        self.check(tree, 'FeedForward', '_forward_silu_gating', zimage._GATING)
        self.check(tree, None, 'clamp_fp16', zimage._CLAMP)

    def test_unet_source(self):
        self.check(self.source('modules/attention.py'), 'GEGLU', 'forward', unet._GEGLU)


@unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip and kernels._installed('triton'), 'NVIDIA CUDA and Triton required')
class RealImageKernelTests(unittest.TestCase):
    @torch.no_grad()
    def test_pointwise_kernels(self):
        device = torch.device('cuda', torch.cuda.current_device())
        kernel = kernels._load_pointwise_kernel()
        for dtype in (torch.float16, torch.bfloat16):
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                continue
            for op in (0, 1, 2):
                with self.subTest(dtype=dtype, op=op):
                    x = torch.randn(2, 64, 256, device=device, dtype=dtype)
                    y = torch.randn_like(x)
                    z = None
                    if op == 0:
                        reference = F.silu(x) * y
                    elif op == 1:
                        reference = F.gelu(x) * y
                    else:
                        y = y[:, :1]
                        z = torch.randn_like(y)
                        reference = torch.addcmul(z, x, 1 + y)
                    actual = kernels._pointwise_launch(kernel, op, x, y, z)
                    self.assertEqual(actual.shape, reference.shape)
                    self.assertEqual(actual.dtype, reference.dtype)
                    torch.testing.assert_close(actual, reference, rtol=0.01, atol=0.01)
                    # Runtime activation is stricter: exact equality and a speed improvement.
