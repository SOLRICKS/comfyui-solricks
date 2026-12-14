# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'nodes'))
from gpu_optimizer import fusion
from gpu_optimizer.fusion import _verified as v, cosmos, hunyuan, kernels, ltx, sd3, wan


class Sample(torch.nn.Module):
    def forward(self, x, scale, shift, options={}):
        options.setdefault('calls', 0)
        options['calls'] += 1
        return x * (1 + scale) + shift


class InplaceSample(torch.nn.Module):
    def forward(self, x, value, gate):
        x += value * gate
        return x


def native_helper(x):
    return x + 1


class DependencySample(torch.nn.Module):
    def forward(self, x, scale, shift):
        return native_helper(x) * (1 + scale) + shift


class NestedSample(torch.nn.Module):
    def forward(self, x, scale, shift):
        def mod(value):
            return value * (1 + scale) + shift
        return mod(x)


class Patcher:
    def __init__(self, layer):
        self.root = torch.nn.Sequential(layer)
        self.object_patches = {}

    def get_model_object(self, name):
        obj = self.root
        for part in name.split('.')[1:]:
            obj = getattr(obj, part)
        return self.object_patches.get(name, obj)

    def add_object_patch(self, name, value):
        self.object_patches[name] = value


def native(op, fallback, x, y, z=None, *, inplace=False):
    return x.add_(y * z) if inplace else fallback()


def fingerprint(cls):
    return v._fingerprint(v._source(cls.forward))


def sample_adapter(ops, ns, block, x, scale, shift, options):
    options.setdefault('calls', 0)
    options['calls'] += 1
    return ops.scale_shift(x, scale, shift)


def dependency_adapter(ops, ns, block, x, scale, shift):
    return ops.scale_shift(ns['native_helper'](x), scale, shift)


def nested_adapter(ops, ns, block, x, scale, shift):
    def mod(value):
        return ops.scale_shift(value, scale, shift)
    return mod(x)


def inplace_adapter(ops, ns, block, x, value, gate):
    return ops.gated_inplace(x, value, gate)


class VerifiedTests(unittest.TestCase):

    def test_scope_and_patch_ownership(self):
        model = Patcher(Sample())
        targets = v.specs(Sample, 'forward', {fingerprint(Sample): sample_adapter})
        self.assertEqual(len(targets), 1)
        with patch.object(kernels, '_installed', return_value=True), patch.object(kernels, '_load_pointwise_kernel', return_value=None):
            state, status = fusion._setup_pointwise(model, model.root, torch.device('cpu'), 'test', targets)
        self.assertIsNotNone(state, status)
        method = model.object_patches['diffusion_model.0.forward']
        self.assertTrue(fusion._owned_fusion(method))
        x, scale, shift = torch.randn(2, 4, 8), torch.randn(2, 1, 8), torch.randn(2, 1, 8)
        opts = {}
        with torch.no_grad():
            self.assertTrue(torch.equal(method(x, scale, shift, opts), x * (1 + scale) + shift))
            self.assertEqual(state.skipped, 0)
            with fusion._fusion_scope(state):
                self.assertTrue(torch.equal(method(x, scale, shift, opts), x * (1 + scale) + shift))
            self.assertEqual(state.skipped, 1)
        self.assertEqual(opts['calls'], 2)
        self.assertIsNone(fusion._ACTIVE_FUSION.get())

    def test_reject_unknown_fingerprint_and_wrong_signature(self):
        self.assertEqual(v.specs(Sample, 'forward', {'0' * 64: sample_adapter}), [])
        self.assertEqual(v.specs(Sample, 'forward', {fingerprint(Sample): inplace_adapter}), [])
        self.assertEqual(v.specs(Sample, 'forward', {fingerprint(Sample): []}), [])
        with patch.object(v.inspect, 'getsource', side_effect=OSError('source missing')):
            self.assertEqual(v.specs(Sample, 'forward', {}), [])

    def test_default_identity_and_no_global_injection(self):
        method = Sample.forward
        original_defaults = method.__defaults__
        _, _, _, optimized = v.specs(Sample, 'forward', {fingerprint(Sample): sample_adapter})[0]
        block = Sample()
        original_options = original_defaults[0].copy()
        original_globals = dict(method.__globals__)
        try:
            original_defaults[0].clear()
            optimized(block, native, method, torch.ones(1), torch.ones(1), torch.ones(1))
            self.assertEqual(original_defaults[0]['calls'], 1)
            self.assertNotIn('_solricks_fusion_ops', method.__globals__)
            self.assertEqual(set(method.__globals__), set(original_globals))
        finally:
            original_defaults[0].clear()
            original_defaults[0].update(original_options)

    def test_defaults_replaced_fall_back(self):
        method = Sample.forward
        _, _, _, optimized = v.specs(Sample, 'forward', {fingerprint(Sample): sample_adapter})[0]
        f = Mock(side_effect=native)
        x = torch.ones(1)
        with patch.object(method, '__defaults__', ({},)):
            self.assertTrue(torch.equal(optimized(Sample(), f, method, x, x, x), x * 3))
        f.assert_not_called()

    def test_dependency_replacement_falls_back(self):
        dep = [('native_helper', (v._fingerprint(v._source(native_helper)),))]
        _, _, _, optimized = v.specs(DependencySample, 'forward', {fingerprint(DependencySample): dependency_adapter}, dep)[0]
        x = torch.ones(2)
        f = Mock(side_effect=native)
        with patch.object(sys.modules[__name__], 'native_helper', lambda x: x + 10):
            out = optimized(DependencySample(), f, DependencySample.forward, x, x, x)
        self.assertTrue(torch.equal(out, torch.full((2,), 23.)))
        f.assert_not_called()

    def test_nested_function_and_inplace_statement(self):
        _, _, _, optimized = v.specs(NestedSample, 'forward', {fingerprint(NestedSample): nested_adapter})[0]
        x = torch.rand(2, 8, 16)
        f = Mock(side_effect=native)
        self.assertTrue(torch.equal(optimized(NestedSample(), f, NestedSample.forward, x, x, x), x * (1 + x) + x))
        f.assert_called_once()
        _, _, _, optimized = v.specs(InplaceSample, 'forward', {fingerprint(InplaceSample): inplace_adapter})[0]
        y = x.clone()
        expected = x + x * x
        self.assertIs(optimized(InplaceSample(), native, InplaceSample.forward, y, x, x), y)
        self.assertTrue(torch.equal(y, expected))

    def test_existing_patch_and_hooks_preserved(self):
        targets = v.specs(Sample, 'forward', {fingerprint(Sample): sample_adapter})
        model = Patcher(Sample())
        existing = object()
        model.object_patches['diffusion_model.0.forward'] = existing
        with patch.object(kernels, '_installed', return_value=True):
            state, _ = fusion._setup_pointwise(model, model.root, torch.device('cpu'), 'test', targets)
        self.assertIsNone(state)
        self.assertIs(model.object_patches['diffusion_model.0.forward'], existing)


class ArithmeticTests(unittest.TestCase):
    def test_ops_preserve_dtype_and_broadcast(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                x = torch.randn(2, 8, 16, dtype=dtype)
                scale, shift = (torch.randn(2, 1, 16, dtype=dtype) for _ in range(2))
                ops = v.Ops(native)
                self.assertTrue(torch.equal(ops.addcmul_mod(shift, x, scale), torch.addcmul(shift, x, 1 + scale)))
                self.assertTrue(torch.equal(ops.scale_shift_addcmul(x, scale, shift), torch.addcmul(x, x, scale).add_(shift)))
                self.assertTrue(torch.equal(ops.scale_shift(x, scale, shift), x * (1 + scale) + shift))
                self.assertTrue(torch.equal(ops.gated(x, scale, shift), x + scale * shift))

    def test_cosmos_views_and_fallback(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch.randn(2, 3, 4, 5, 16, dtype=dtype)
            scale, shift = (torch.randn(2, 3, 1, 1, 16, dtype=dtype) for _ in range(2))
            f = Mock(side_effect=native)
            ops = v.Ops(f)
            actual = ops.cosmos_mod(x, scale, shift)
            self.assertTrue(torch.equal(actual, x * (1 + scale) + shift))
            self.assertEqual(actual.stride(), x.stride())
            _, _, flat, gain, bias = f.call_args.args
            self.assertEqual(tuple(flat.shape), (6, 20, 16))
            self.assertEqual(flat.untyped_storage().data_ptr(), x.untyped_storage().data_ptr())
            self.assertEqual(gain.untyped_storage().data_ptr(), scale.untyped_storage().data_ptr())
            self.assertEqual(bias.untyped_storage().data_ptr(), shift.untyped_storage().data_ptr())
            f.reset_mock()
            z = x.transpose(2, 3)
            self.assertTrue(torch.equal(ops.cosmos_mod(z, scale, shift), z * (1 + scale) + shift))
            f.assert_not_called()
            # Per-batch modulation across time cannot always be flattened without a copy.
            f.reset_mock()
            scale, shift = scale[:, :1], shift[:, :1]
            self.assertTrue(torch.equal(ops.cosmos_mod(x, scale, shift), x * (1 + scale) + shift))
            f.assert_not_called()

    def test_wan_keeps_training_native(self):
        ops = v.Ops(Mock(side_effect=native))
        x, shift, scale = (torch.rand(1, 4, 8) for _ in range(3))
        fn = Mock(return_value=x)
        repeat = Mock(side_effect=lambda e, x: e)
        manager = types.SimpleNamespace(in_training=True)
        norm = Mock(side_effect=lambda x: x)
        self.assertIs(ops.wan_modulate(fn, repeat, manager, x, norm, shift, scale), x)
        repeat.assert_not_called()
        ops.fusion.assert_not_called()
        manager.in_training = False
        self.assertTrue(torch.equal(ops.wan_modulate(fn, repeat, manager, x, norm, shift, scale), torch.addcmul(shift, x, 1 + scale)))
        self.assertEqual(repeat.call_count, 2)

    @torch.no_grad()
    def test_new_op_exact_and_fast_probe(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch.randn(2, 64, 256, dtype=dtype)
            scale, shift = (torch.randn(2, 1, 256, dtype=dtype) for _ in range(2))
            state = fusion._PointwiseFusion('LTX', x.device, None)
            expected = torch.addcmul(x, x, scale).add_(shift)
            state._launch = Mock(return_value=expected.clone())
            times = iter((2., 1., 2., 1.))
            state._timed = Mock(side_effect=lambda fn: (fn(), next(times)))
            with patch.object(kernels, '_capturing', return_value=False), patch('torch.cuda.mem_get_info', return_value=(2**30, 2**31)):
                self.assertTrue(fusion._pointwise_equal(6, v.Ops(state).scale_shift_addcmul(x, scale, shift), expected))
                self.assertTrue(fusion._pointwise_equal(6, v.Ops(state).scale_shift_addcmul(x, scale, shift), expected))
            self.assertEqual((state.probes, state.calls), (1, 1))

    @torch.no_grad()
    def test_new_op_rejects_mismatch(self):
        x = torch.ones(2, 64, 256, dtype=torch.float16)
        scale, shift = torch.ones(2, 1, 256, dtype=x.dtype), torch.ones(2, 1, 256, dtype=x.dtype)
        state = fusion._PointwiseFusion('LTX', x.device, None)
        state._launch = Mock(return_value=torch.zeros_like(x))
        with patch.object(kernels, '_capturing', return_value=False), patch('torch.cuda.mem_get_info', return_value=(2**30, 2**31)):
            for _ in range(2):
                self.assertTrue(torch.equal(v.Ops(state).scale_shift_addcmul(x, scale, shift), torch.full_like(x, 3)))
        self.assertEqual(state.calls, 0)
        self.assertEqual(state._launch.call_count, 1)


class StaticAdapterTests(unittest.TestCase):
    def test_ltx_video_legacy_and_current(self):
        def rms(x):
            return x * 0.5

        comfy = types.SimpleNamespace(
            model_management=types.SimpleNamespace(in_training=False),
            ldm=types.SimpleNamespace(common_dit=types.SimpleNamespace(rms_norm=rms)),
            quant_ops=types.SimpleNamespace(ck=types.SimpleNamespace(
                rms_adaln=lambda x, scale, shift: rms(x) * (1 + scale) + shift)),
        )
        x = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8) / 32
        table = torch.ones(6, 8) / 4
        timestep = torch.zeros(1, 3, 48)
        shift, scale, gate, fs, fc, fg = table[None, None].unbind(dim=2)
        for adapter in (ltx._legacy_forward, ltx._video_forward):
            with self.subTest(adapter=adapter.__name__):
                block = types.SimpleNamespace(
                    scale_shift_table=table, cross_attention_adaln=False,
                    attn1=Mock(side_effect=lambda y, **kw: y * .5),
                    attn2=Mock(side_effect=lambda y, **kw: y * .25),
                    ff=lambda y: y * .125,
                )
                result = x.clone()
                if adapter is ltx._legacy_forward:
                    norm = torch.addcmul(rms(x), rms(x), scale).add_(shift)
                    result.addcmul_(norm * .5, gate)
                    extra = ()
                else:
                    result += (rms(x) * (1 + scale) + shift) * .5 * gate
                    extra = ('self-mask', None)
                result += result * .25
                y = rms(result)
                result.addcmul_(torch.addcmul(y, y, fc).add_(fs) * .125, fg)
                value = x.clone()
                f = Mock(side_effect=native)
                actual = adapter(v.Ops(f), {'comfy': comfy}, block, value, None, None,
                                 timestep, None, {}, *extra)
                self.assertIs(actual, value)
                self.assertTrue(torch.equal(actual, result))
                self.assertEqual(f.call_count, 2)
                if extra:
                    self.assertEqual(block.attn1.call_args.kwargs['mask'], 'self-mask')
                else:
                    self.assertNotIn('mask', block.attn1.call_args.kwargs)

    def test_ltx_av_preserves_attention_masks_and_disabled_streams(self):
        # A minimal independent AV block: no checkpoints or ComfyUI imports.
        def rms(x):
            return x

        comfy = types.SimpleNamespace(
            model_management=types.SimpleNamespace(in_training=True),
            ldm=types.SimpleNamespace(common_dit=types.SimpleNamespace(rms_norm=rms)),
        )
        vx = torch.ones(1, 3, 8)
        ax = torch.ones(1, 2, 8)
        table = torch.zeros(6, 8)
        table[2] = table[5] = 1

        def ada_values(table, batch, timestep, selection=slice(None)):
            return table[None, None, selection].unbind(dim=2)

        block = types.SimpleNamespace(
            scale_shift_table=table, audio_scale_shift_table=table,
            get_ada_values=ada_values,
            attn1=Mock(side_effect=lambda x, **kw: x.clone()),
            attn2=Mock(), audio_attn1=Mock(side_effect=lambda x, **kw: x.clone()),
            audio_attn2=Mock(),
            _apply_text_cross_attention=lambda x, *args: torch.zeros_like(x),
            ff=lambda x: x.clone(), audio_ff=lambda x: x.clone(),
        )
        for run_video, run_audio in ((True, False), (False, True), (True, True)):
            options = dict(run_vx=run_video, run_ax=run_audio,
                           a2v_cross_attn=False, v2a_cross_attn=False)
            video, audio = vx.clone(), ax.clone()
            f = Mock(side_effect=native)
            block.attn1.reset_mock()
            block.audio_attn1.reset_mock()
            out_video, out_audio = ltx._av_forward(
                v.Ops(f), {'comfy': comfy}, block, (video, audio), None, None,
                None, None, None, None, None, None, None, None, None, None, None,
                options, 'video-mask', None, None)
            self.assertIs(out_video, video)
            self.assertIs(out_audio, audio)
            self.assertTrue(torch.equal(video, vx * (4 if run_video else 1)))
            self.assertTrue(torch.equal(audio, ax * (4 if run_audio else 1)))
            self.assertEqual(block.attn1.call_count, int(run_video))
            self.assertEqual(block.audio_attn1.call_count, int(run_audio))
            if run_video:
                self.assertEqual(block.attn1.call_args.kwargs['mask'], 'video-mask')
            if run_audio:
                self.assertNotIn('mask', block.audio_attn1.call_args.kwargs)
            self.assertEqual(f.call_count, 2 if run_audio else 0)


class RegistrationTests(unittest.TestCase):
    def test_new_model_families_dispatch(self):
        families = {'comfy.ldm.wan.model': 'wan', 'comfy.ldm.lightricks.model': 'ltx',
                    'comfy.ldm.lightricks.av_model': 'ltx', 'comfy.ldm.hunyuan_video.model': 'hunyuan',
                    'comfy.ldm.modules.diffusionmodules.mmdit': 'sd3', 'comfy.ldm.cosmos.predict2': 'cosmos'}
        for module, name in families.items():
            self.assertEqual(fusion._FAMILIES[module], name)
            self.assertTrue(callable(importlib.import_module('gpu_optimizer.fusion.' + name).setup))

    def test_all_static_variants_registered(self):
        variants = (
            (wan._CURRENT, wan._current_forward), (wan._LEGACY, wan._legacy_forward),
            (ltx._VIDEO, ltx._video_forward), (ltx._LEGACY, ltx._legacy_forward),
            (ltx._AV, ltx._av_forward), (hunyuan._REFINER, hunyuan._refiner_forward),
            (sd3._POST, sd3._post_attention), (sd3._POST_X, sd3._post_attention_x),
            (cosmos._BLOCK, cosmos._block_forward),
        )
        self.assertEqual(len({digest for digest, _ in variants}), 9)
        for digest, adapter in variants:
            self.assertRegex(digest, r'^[0-9a-f]{64}$')
            self.assertTrue(callable(adapter))


@unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip and kernels._installed('triton'), 'NVIDIA CUDA and Triton required')
class RealKernelTests(unittest.TestCase):
    @torch.inference_mode()
    def test_ltx_addcmul_rounding_cuda(self):
        device = torch.device('cuda', torch.cuda.current_device())
        kernel = kernels._load_pointwise_kernel()
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                continue
            generator = torch.Generator(device=device).manual_seed(606)
            x = torch.randn(2, 64, 256, dtype=dtype, device=device, generator=generator)
            scale, shift = (torch.randn(2, 1, 256, dtype=dtype, device=device, generator=generator) for _ in range(2))
            if dtype == torch.float32:
                # Cancellation distinguishes a rounded multiply from FMA.
                x[0, 0, 0] = 1 + 2**-23
                scale[0, 0, 0] = -1 + 2**-24
                shift[0, 0, 0] = 0
            expected = torch.addcmul(x, x, scale).add_(shift)
            actual = kernels._pointwise_launch(kernel, 6, x, scale, shift)
            self.assertTrue(fusion._pointwise_equal(6, actual, expected), str(dtype))


if __name__ == '__main__':
    unittest.main()
