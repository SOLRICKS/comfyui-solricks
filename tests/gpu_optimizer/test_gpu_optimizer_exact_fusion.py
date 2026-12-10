# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import ast
import functools
import os
import sys
import types
import unittest
from pathlib import Path
from typing import Optional
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'nodes'))
from gpu_optimizer import fusion
from gpu_optimizer.fusion import flux, ideogram, kernels, krea, qwen, zimage


def reference(op, x, y, z=None):
    if op == 3:
        return x + y * z
    if op == 4:
        return (1 + y) * x + z
    if op == 5:
        return x * (1 + y)
    raise AssertionError(op)


def mock_launch(kernel, op, x, y, z=None, *, out=None):
    result = reference(op, x, y, z)
    return out.copy_(result) if out is not None else result


def native_fusion(op, native, x, y, z=None, *, inplace=False):
    return x.add_(y * z) if inplace else native()


class ExactProbeTests(unittest.TestCase):
    def setUp(self):
        self.state = fusion._PointwiseFusion('test', torch.device('cpu'), None)
        self.capture = patch.object(kernels, '_capturing', return_value=False)
        self.capture.start()
        self.addCleanup(self.capture.stop)

    @torch.no_grad()
    def test_gate_scale_probe_all_activation_dtypes(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch.randn(2, 64, 256, dtype=dtype)
            gate = torch.randn(2, 1, 256, dtype=dtype)
            hidden = torch.randn_like(x)
            for op, z in ((3, hidden), (4, gate), (5, None)):
                with self.subTest(dtype=dtype, op=op):
                    state = fusion._PointwiseFusion('test', x.device, None)
                    state._launch = Mock(side_effect=lambda op, a, b, c: reference(op, a, b, c))
                    native = lambda: reference(op, x, gate, z)
                    times = iter((2., 1., 2., 1.))
                    state._timed = Mock(side_effect=lambda fn: (fn(), next(times)))
                    with patch('torch.cuda.mem_get_info', return_value=(2**30, 2**31)):
                        first = state(op, native, x, gate, z)
                        second = state(op, native, x, gate, z)
                    self.assertTrue(fusion._pointwise_equal(op, first, native()))
                    self.assertTrue(fusion._pointwise_equal(op, second, native()))
                    self.assertEqual((state.probes, state.calls), (1, 1))

    def test_bitwise_signed_zero_and_dtype(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            positive = torch.zeros(4, dtype=dtype)
            negative = -positive
            self.assertTrue(torch.equal(positive, negative))
            self.assertFalse(fusion._pointwise_equal(3, positive, negative))
            self.assertTrue(fusion._pointwise_equal(3, negative, negative.clone()))
        self.assertFalse(fusion._pointwise_equal(3, torch.ones(4), torch.ones(4, dtype=torch.float16)))

    @torch.no_grad()
    def test_mixed_dtype_and_broadcast_fallback(self):
        x = torch.randn(2, 64, 256, dtype=torch.float16)
        gate = torch.randn(64, 256, dtype=torch.float32)
        hidden = torch.randn_like(x)
        self.state._launch = Mock()
        actual = fusion._gated_residual(self.state, x, gate, hidden)
        self.assertTrue(torch.equal(actual, x + gate * hidden))
        self.assertEqual(self.state.probes, 0)
        self.state._launch.assert_not_called()
        self.assertFalse(self.state._eligible(3, x, gate.unsqueeze(0), hidden))

    @torch.no_grad()
    def test_new_ops_reject_noncontiguous_output_probe(self):
        x = torch.randn(2, 64, 256, dtype=torch.float16)
        y = torch.randn(2, 1, 256, dtype=x.dtype)
        z = torch.randn_like(x)
        expected = reference(3, x, y, z)
        different_stride = expected.transpose(0, 1).contiguous().transpose(0, 1)
        self.assertTrue(torch.equal(expected, different_stride))
        self.assertFalse(fusion._pointwise_equal(3, different_stride, expected))

    @torch.inference_mode()
    def test_inplace_probe_preserves_alias_and_does_not_replay(self):
        x = torch.randn(64, 256, dtype=torch.bfloat16)
        gate = torch.randn(1, 256, dtype=x.dtype)
        hidden = torch.randn_like(x)
        expected = reference(3, x, gate, hidden)
        alias = x.view_as(x)
        times = iter((2., 1., 2., 1.))
        self.state._timed = Mock(side_effect=lambda fn: (fn(), next(times)))
        with (patch('torch.cuda.mem_get_info', return_value=(2**30, 2**31)),
              patch.object(kernels, '_pointwise_launch', side_effect=mock_launch) as launch):
            first = fusion._gated_residual(self.state, x, gate, hidden, inplace=True)
            self.assertIs(first, x)
            self.assertTrue(fusion._pointwise_equal(3, alias, expected))
            expected2 = reference(3, x, gate, hidden)
            second = fusion._gated_residual(self.state, x, gate, hidden, inplace=True)
            self.assertIs(second, x)
            self.assertTrue(fusion._pointwise_equal(3, alias, expected2))
            self.assertIs(launch.call_args.kwargs['out'], x)
            self.assertEqual((self.state.probes, self.state.calls), (1, 1))
            before = x.clone()
            def partial(*args, **kwargs):
                kwargs['out'].add_(1)
                raise RuntimeError('no available kernel')
            launch.side_effect = partial
            with self.assertRaisesRegex(RuntimeError, 'no available kernel'):
                fusion._gated_residual(self.state, x, gate, hidden, inplace=True)
            self.assertTrue(torch.equal(x, before + 1))

    @torch.inference_mode()
    def test_inplace_shared_storage_uses_native(self):
        x = torch.randn(64, 256, dtype=torch.float16)
        expected = x + x * x
        with patch.object(kernels, '_pointwise_launch') as launch:
            self.assertIs(fusion._gated_residual(self.state, x, x, x, inplace=True), x)
            launch.assert_not_called()
        self.assertTrue(torch.equal(x, expected))
        self.assertEqual(self.state.probes, 0)

    @torch.no_grad()
    def test_inplace_noninference_keeps_version_counter(self):
        x = torch.ones(64, 256)
        gate = torch.ones(1, 256)
        before = x._version
        with patch.object(kernels, '_pointwise_launch') as launch:
            fusion._gated_residual(self.state, x, gate, x.clone(), inplace=True)
            launch.assert_not_called()
        self.assertEqual(x._version, before + 1)

    def test_source_digest_ignores_comments_not_operations(self):
        a = 'def f(x):\n    "doc"\n    return x + 1\n'
        b = 'def f(x):\n    # comment\n    return x+1\n'
        self.assertEqual(fusion._source_digest(a), fusion._source_digest(b))
        self.assertNotEqual(fusion._source_digest(a), fusion._source_digest(b.replace('+', '-')))


# Small native modules reproduce the arithmetic of each source-guarded adapter.
def clamp_fp16(x):
    if x.dtype == torch.float16:
        return torch.nan_to_num(x, nan=0.0, posinf=65504, neginf=-65504)
    return x


def modulate(x, scale, timestep_zero_index=None):
    if timestep_zero_index is None:
        return x * (1 + scale.unsqueeze(1))
    else:
        scale = (1 + scale.unsqueeze(1))
        actual_batch = scale.size(0) // 2
        slices = timestep_zero_index
        invert = invert_slices(timestep_zero_index, x.shape[1])
        for s in slices:
            x[:, s[0]:s[1]] *= scale[actual_batch:]
        for s in invert:
            x[:, s[0]:s[1]] *= scale[:actual_batch]
        return x


def apply_gate(gate, x, timestep_zero_index=None):
    if timestep_zero_index is None:
        return gate * x
    else:
        actual_batch = gate.size(0) // 2
        slices = timestep_zero_index
        invert = invert_slices(timestep_zero_index, x.shape[1])
        for s in slices:
            x[:, s[0]:s[1]] *= gate[actual_batch:]
        for s in invert:
            x[:, s[0]:s[1]] *= gate[:actual_batch]
        return x


def invert_slices(slices, length):
    return [(0, length)] if not slices else []


class LuminaBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.modulation = True
        self.adaLN_modulation = torch.nn.Identity()
        self.attention_norm1 = self.attention_norm2 = torch.nn.Identity()
        self.ffn_norm1 = self.ffn_norm2 = torch.nn.Identity()
        self.feed_forward = torch.nn.Identity()
        self.attention = lambda x, *a, **k: x * 0.75

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, freqs_cis: torch.Tensor,
                adaln_input: Optional[torch.Tensor]=None, timestep_zero_index=None,
                transformer_options={}):
        if self.modulation:
            assert adaln_input is not None
            scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation(adaln_input).chunk(4, dim=1)
            x = x + apply_gate(gate_msa.unsqueeze(1).tanh(), self.attention_norm2(
                clamp_fp16(self.attention(
                    modulate(self.attention_norm1(x), scale_msa, timestep_zero_index=timestep_zero_index),
                    x_mask,
                    freqs_cis,
                    transformer_options=transformer_options,
                ))), timestep_zero_index=timestep_zero_index
            )
            x = x + apply_gate(gate_mlp.unsqueeze(1).tanh(), self.ffn_norm2(
                clamp_fp16(self.feed_forward(
                    modulate(self.ffn_norm1(x), scale_mlp, timestep_zero_index=timestep_zero_index),
                ))), timestep_zero_index=timestep_zero_index
            )
        else:
            assert adaln_input is None
            x = x + self.attention_norm2(
                clamp_fp16(self.attention(
                    self.attention_norm1(x),
                    x_mask,
                    freqs_cis,
                    transformer_options=transformer_options,
                ))
            )
            x = x + self.ffn_norm2(
                self.feed_forward(
                    self.ffn_norm1(x),
                )
            )
        return x


def modulated_norm(x, norm, scale, shift, modulation_dims):
    return torch.addcmul(shift, norm(x), 1 + scale)


def AttentionTensorContainer(x):
    return x


def attention(q, k, v, **kwargs):
    return q.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.run_fusion = Mock(side_effect=native_fusion)
        self.x = torch.randn(2, 8, 16, dtype=torch.bfloat16)
        self.params = torch.randn(2, 64, dtype=self.x.dtype) * 0.2

    def assert_exact(self, result, expected):
        self.assertTrue(fusion._pointwise_equal(3, result, expected))

    def test_lumina_source_and_residual(self):
        core = types.SimpleNamespace(__name__=__name__, apply_gate=apply_gate, modulate=modulate,
                                     clamp_fp16=clamp_fp16, JointTransformerBlock=LuminaBlock)
        specs = zimage._block_specs(core)
        self.assertEqual(len(specs), 1)
        self.assertTrue(fusion._source_matches(LuminaBlock.forward, fusion._source_tree(specs[0][2]), __name__))
        block = LuminaBlock()
        actual = specs[0][3](block, self.run_fusion, LuminaBlock.forward, self.x, None, None, self.params)
        self.assert_exact(actual, block(self.x, None, None, self.params))
        self.assertEqual([call.args[0] for call in self.run_fusion.call_args_list], [5, 3, 5, 3])

    def test_krea_scale_shift_gate(self):
        scale, gate, scale2, gate2 = (t.unsqueeze(1) for t in self.params.chunk(4, dim=-1))
        shift = gate * 0.25
        shift2 = gate2 * 0.25
        block = types.SimpleNamespace(mod=lambda _: (scale, shift, gate, scale2, shift2, gate2),
                                      prenorm=torch.nn.Identity(), postnorm=torch.nn.Identity(),
                                      attn=lambda x, *a, **k: x * 0.75, mlp=lambda x: x * 0.5)
        first = self.x + gate * (((1 + scale) * self.x + shift) * 0.75)
        expected = first + gate2 * (((1 + scale2) * first + shift2) * 0.5)
        result = krea._block(block, self.run_fusion, Mock(), self.x, None, None)
        self.assert_exact(result, expected)
        self.assertEqual([call.args[0] for call in self.run_fusion.call_args_list], [4, 3, 4, 3])
        native = Mock(return_value='reference')
        self.assertEqual(krea._block(block, self.run_fusion, native, self.x, None, None, timestep_zero_index=3), 'reference')

    def test_ideogram_gate(self):
        params = self.params.unsqueeze(1)
        block = types.SimpleNamespace(adaln_modulation=torch.nn.Identity(), attention_norm1=torch.nn.Identity(),
                                      attention_norm2=torch.nn.Identity(), ffn_norm1=torch.nn.Identity(),
                                      ffn_norm2=torch.nn.Identity(), attention=lambda x, *a, **k: x * 0.75,
                                      feed_forward=lambda x: x * 0.5)
        s, g, s2, g2 = params.chunk(4, dim=-1)
        first = self.x + g.tanh() * ((self.x * (1.0 + s)) * 0.75)
        expected = first + g2.tanh() * ((first * (1.0 + s2)) * 0.5)
        actual = ideogram._block(block, self.run_fusion, Mock(), self.x, None, None, params)
        self.assert_exact(actual, expected)
        self.assertEqual([call.args[0] for call in self.run_fusion.call_args_list], [3, 3])

    def test_qwen_native_addcmul_preserved(self):
        img, txt = self.x, self.x * 0.25
        p = torch.cat((self.params, self.params[..., :32]), dim=-1)
        def mod(x, params, timestep_zero_index=None):
            shift, scale, gate = (t.unsqueeze(1) for t in params.chunk(3, dim=-1))
            return torch.addcmul(shift, x, 1 + scale), gate
        def gate(x, y, g, timestep_zero_index=None):
            return torch.addcmul(y, g, x)
        block = types.SimpleNamespace(img_mod=lambda _: p, txt_mod=lambda _: p,
            img_norm1=torch.nn.Identity(), img_norm2=torch.nn.Identity(),
            txt_norm1=torch.nn.Identity(), txt_norm2=torch.nn.Identity(),
            _modulate=mod, _apply_gate=Mock(side_effect=gate),
            attn=lambda **kw: (kw['hidden_states'], kw['encoder_hidden_states']),
            img_mlp=lambda x: x * 0.5, txt_mlp=lambda x: x * 0.75)
        a, b = p.chunk(2, dim=-1)
        i, ig = mod(img, a)
        t, tg = mod(txt, a)
        img1, txt1 = gate(i, img, ig), txt + tg * t
        i, ig = mod(img1, b)
        t, tg = mod(txt1, b)
        expected = torch.addcmul(txt1, tg, t * 0.75), gate(i * 0.5, img1, ig)
        result = qwen._block(block, self.run_fusion, Mock(), img, txt, None, None)
        for actual, ref in zip(result, expected):
            self.assert_exact(actual, ref)
        self.assertEqual(block._apply_gate.call_count, 2)
        self.assertEqual([call.args[0] for call in self.run_fusion.call_args_list], [3])

    def test_flux_residual_without_swiglu_and_preserves_attention_patches(self):
        x, txt = self.x.clone(), self.x[:, :2].contiguous().clone()
        def make_mod(gain):
            return types.SimpleNamespace(scale=torch.zeros(2, 1, 16, dtype=x.dtype),
                shift=torch.zeros(2, 1, 16, dtype=x.dtype), gate=torch.full((2, 1, 16), gain, dtype=x.dtype))
        a, b = make_mod(0.25), make_mod(0.5)
        mods = ((a, b), (a, b))
        attn = types.SimpleNamespace(qkv=lambda x: torch.cat((x, x, x), dim=-1),
            norm=lambda q, k, v: (q, k), proj=torch.nn.Identity())
        block = types.SimpleNamespace(modulation=False, num_heads=2, comfy_attention=None,
            img_attn=attn, txt_attn=attn, img_norm1=torch.nn.Identity(), img_norm2=torch.nn.Identity(),
            txt_norm1=torch.nn.Identity(), txt_norm2=torch.nn.Identity(),
            img_mlp=torch.nn.Identity(), txt_mlp=torch.nn.Identity())
        expected_x = x + x * a.gate
        expected_x = expected_x + expected_x * b.gate
        expected_txt = txt + txt * a.gate
        expected_txt = expected_txt + expected_txt * b.gate
        output_patch = Mock(side_effect=lambda out, extra: out)
        options = {'patches': {'attn1_output_patch': [output_patch]}}
        result = flux._double_block(block, self.run_fusion, attention, x, txt, mods, None, transformer_options=options)
        self.assertIs(result[0], x)
        self.assertIs(result[1], txt)
        self.assert_exact(result[0], expected_x)
        self.assert_exact(result[1], expected_txt)
        self.assertEqual(self.run_fusion.call_count, 4)
        self.assertTrue(all(call.kwargs['inplace'] for call in self.run_fusion.call_args_list))
        self.assertEqual(output_patch.call_args.args[1]['img_slice'], [2, 10])

    def test_flux_single_gelu_residual(self):
        x = self.x.clone()
        scale = torch.zeros(2, 1, 16, dtype=x.dtype)
        mod = types.SimpleNamespace(scale=scale, shift=scale, gate=scale + 0.25)
        block = types.SimpleNamespace(modulation=False, hidden_size=16, num_heads=2,
            mlp_hidden_dim_first=16, pre_norm=torch.nn.Identity(), norm=lambda q, k, v: (q, k),
            linear1=lambda x: torch.cat((x, x, x, x), dim=-1),
            linear2=lambda t: t[..., :16] + t[..., 16:], yak_mlp=False,
            mlp_act=torch.nn.GELU(approximate='tanh'), comfy_attention=None)
        expected = x + (x + block.mlp_act(x)) * mod.gate
        result = flux._single_block(block, self.run_fusion, attention, x, mod, None)
        self.assertIs(result, x)
        self.assert_exact(result, expected)
        self.assertEqual(self.run_fusion.call_count, 1)


class SourceCompatibilityTests(unittest.TestCase):
    def check(self, file, cls, refs):
        configured = os.environ.get('SOLRICKS_COMFY_DIR')
        root = Path(configured) if configured else ROOT.parent.parent
        path = root / 'comfy' / 'ldm' / file
        if not path.is_file():
            self.skipTest(f'ComfyUI source unavailable: {file}')
        tree = ast.parse(path.read_text(encoding='utf-8'))
        node = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls), None)
        if node is None:
            self.skipTest(f'{cls} unavailable; native path retained')
        method = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == 'forward'), None)
        if method is None:
            self.skipTest(f'{cls}.forward unavailable; native path retained')
        source = ast.unparse(method)
        actual = fusion._source_digest(source) if refs[0].startswith('sha256:') else fusion._source_tree(source)
        if actual not in tuple(fusion._source_reference(ref) for ref in refs):
            self.skipTest(f'{cls}.forward source changed; native path retained')

    def test_flux_double_source(self):
        self.check('flux/layers.py', 'DoubleStreamBlock', (flux._DOUBLE_BLOCK, flux._DOUBLE_CHUNKED))

    def test_flux_single_source(self):
        self.check('flux/layers.py', 'SingleStreamBlock', (flux._SINGLE_BLOCK, flux._SINGLE_HELPER, flux._SINGLE_CHUNKED))

    def test_krea_block_source(self):
        self.check('krea2/model.py', 'SingleStreamBlock', (krea._BLOCK,))

    def test_ideogram_block_source(self):
        self.check('ideogram4/model.py', 'Ideogram4TransformerBlock', (ideogram._BLOCK,))

    def test_qwen_block_source(self):
        self.check('qwen_image/model.py', 'QwenImageTransformerBlock', (qwen._BLOCK,))

    def test_lumina_block_source(self):
        self.check('lumina/model.py', 'JointTransformerBlock', (zimage._BLOCK,))


@unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip and kernels._installed('triton'), 'NVIDIA CUDA and Triton required')
class RealExactKernelTests(unittest.TestCase):
    @torch.inference_mode()
    def test_gate_scale_rounding_on_cuda(self):
        device = torch.device('cuda', torch.cuda.current_device())
        kernel = kernels._load_pointwise_kernel()
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                continue
            x = torch.randn(2, 64, 256, dtype=dtype, device=device)
            gate = torch.randn(2, 1, 256, dtype=dtype, device=device)
            hidden = torch.randn(2, 64, 512, dtype=dtype, device=device)[..., :256]
            for op, z in ((3, hidden), (4, gate), (5, None)):
                with self.subTest(dtype=dtype, op=op):
                    expected = reference(op, x, gate, z)
                    actual = kernels._pointwise_launch(kernel, op, x, gate, z)
                    self.assertTrue(fusion._pointwise_equal(op, actual, expected))
            expected = reference(3, x, gate, hidden)
            self.assertIs(kernels._pointwise_launch(kernel, 3, x, gate, hidden, out=x), x)
            self.assertTrue(fusion._pointwise_equal(3, x, expected))

    @torch.inference_mode()
    def test_gate_rounding_boundary_values_on_cuda(self):
        device = torch.device('cuda', torch.cuda.current_device())
        kernel = kernels._load_pointwise_kernel()
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                continue
            tiny = torch.finfo(dtype).tiny
            eps = torch.finfo(dtype).eps
            x = torch.tensor([0., -0., tiny, -tiny, tiny * eps, -tiny * eps, 1., -1.], dtype=dtype, device=device).repeat(2048).reshape(64, 256)
            gate = torch.tensor([-1., 1., 0.5, -0.5, 1., 1., 1. + eps, 1. + eps], dtype=dtype, device=device).repeat(32).reshape(1, 256)
            hidden = x.flip(-1).contiguous()
            actual = kernels._pointwise_launch(kernel, 3, x, gate, hidden)
            expected = reference(3, x, gate, hidden)
            self.assertTrue(fusion._pointwise_equal(3, actual, expected), str(dtype))


if __name__ == '__main__':
    unittest.main()
