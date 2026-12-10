# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import sys
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'nodes'))
from gpu_optimizer import quantized_gemm as gemm


@dataclass(frozen=True)
class Params:
    orig_shape: tuple
    orig_dtype: torch.dtype
    scale: torch.Tensor
    block_scale: torch.Tensor | None = None
    transposed: bool = False


Params.__module__ = 'comfy_kitchen.tensor.test_fixture'


class Quant(torch.Tensor):
    pass


def prepared(fmt, m=512, k=256):
    x = torch.Tensor._make_subclass(Quant, torch.empty(m, k, dtype=torch.bfloat16), False)
    x._layout_cls = gemm._BLOCK_FORMATS[fmt][0]
    if fmt == 'mxfp8':
        x._qdata = torch.empty(m, k, dtype=torch.float8_e4m3fn)
        scales = torch.empty(((m + 127) // 128) * 128, ((k // 32 + 3) // 4) * 4,
                             dtype=torch.float8_e8m0fnu)
        x._params = Params((m, k), x.dtype, scales)
    else:
        x._qdata = torch.empty(m, k // 2, dtype=torch.uint8)
        scales = torch.empty(((m + 127) // 128) * 128, ((k // 16 + 3) // 4) * 4,
                             dtype=torch.float8_e4m3fn)
        x._params = Params((m, k), x.dtype, torch.tensor(0.125), scales)
    return x


class BlockGemmTests(unittest.TestCase):
    def setUp(self):
        self.names = ('cuda', 'triton', 'eager')
        self.state = (self.names, frozenset(self.names), frozenset(), None)
        self.registry = Mock()
        self.registry.selection_state.return_value = self.state
        self.registry.list_backends.return_value = {
            name: dict(available=True, disabled=False,
                       capabilities=('scaled_mm_nvfp4', 'scaled_mm_mxfp8')) for name in self.names}
        self.tuner = gemm.GemmTuner(torch.device('cpu'), Quant, self.registry, None)

    def formats(self):
        return tuple(fmt for fmt in gemm._BLOCK_FORMATS
                     if fmt != 'mxfp8' or hasattr(torch, 'float8_e8m0fnu'))

    def test_native_candidates_respect_hardware_and_registry(self):
        x, w = torch.empty(512, 256), torch.empty(256, 256)
        for fmt in gemm._BLOCK_FORMATS:
            with self.subTest(fmt=fmt), patch.object(gemm, '_block_backend_available', side_effect=lambda f, n: n == 'cuda'):
                for capability in ((8, 6), (8, 9), (9, 0)):
                    self.assertEqual(self.tuner._hardware_candidates(fmt, self.state, x, w, capability), ())
                for capability in ((10, 0), (12, 0), (12, 1)):
                    self.assertEqual(self.tuner._hardware_candidates(fmt, self.state, x, w, capability),
                                     (('block_tensorcore', (fmt, 'cuda')),))
                disabled = (self.names, frozenset(self.names), frozenset(('cuda',)), None)
                self.assertEqual(self.tuner._hardware_candidates(fmt, disabled, x, w, (12, 0)), ())
        self.registry.selection_state.return_value = (*self.state[:-1], 'cuda')
        self.assertIsNone(gemm._registry_state(self.registry))

    def test_no_split_or_emulation_candidates(self):
        x, w = torch.empty(4096, 256), torch.empty(256, 256)
        for fmt in gemm._BLOCK_FORMATS:
            for fast in (False, True):
                self.tuner.hardware_fast = fast
                with (patch.object(gemm, '_capability', return_value=(12, 0)),
                      patch.object(gemm, '_block_backend_available', side_effect=lambda f, n: n == 'cuda'),
                      patch.object(gemm, '_split_sizes', side_effect=AssertionError('unsafe split'))):
                    self.assertEqual(self.tuner._candidates((fmt, self.state), x, w),
                                     (('block_tensorcore', (fmt, 'cuda')),))
        with patch.object(torch.nn.functional, 'scaled_mm', None, create=True):
            self.assertFalse(gemm._block_backend_available('mxfp8', 'eager'))
            self.assertFalse(gemm._block_backend_available('nvfp4', 'eager'))

    def test_layout_accepts_only_original_block_storage(self):
        for fmt in self.formats():
            with self.subTest(fmt=fmt):
                x = prepared(fmt)
                p = x._params
                self.assertIsNotNone(gemm._block_layout(x, fmt, x.device, x.dtype))
                x._params = replace(p, transposed=True)
                self.assertIsNone(gemm._block_layout(x, fmt, x.device, x.dtype))
                x._params = replace(p, orig_shape=(1, 1))
                self.assertIsNone(gemm._block_layout(x, fmt, x.device, x.dtype))
                field = 'scale' if fmt == 'mxfp8' else 'block_scale'
                x._params = replace(p, **{field: getattr(p, field)[:1]})
                self.assertIsNone(gemm._block_layout(x, fmt, x.device, x.dtype))
                x._params = p
                x._qdata = x._qdata[:, ::2]
                self.assertIsNone(gemm._block_layout(x, fmt, x.device, x.dtype))
        x = prepared('nvfp4')
        x._params = replace(x._params, scale=torch.ones(2))
        self.assertIsNone(gemm._block_layout(x, 'nvfp4', x.device, x.dtype))

    @torch.no_grad()
    def test_prepared_linear_gate_and_legacy_gpu_fallback(self):
        for fmt in self.formats():
            x, w = prepared(fmt), prepared(fmt, 256)
            module = torch.nn.Linear(4, 4, bias=False)
            module.quant_format = fmt
            with patch.object(gemm, '_capturing', return_value=False):
                with patch.object(gemm, '_capability', return_value=(8, 6)):
                    self.assertIsNone(self.tuner._layout(module, x, w, None))
                    native = Mock(return_value='native')
                    self.assertEqual(self.tuner('layer', module, native, x, w, None), 'native')
                    native.assert_called_once_with(x, w, None)
                with patch.object(gemm, '_capability', return_value=(12, 0)):
                    self.assertIsNotNone(self.tuner._layout(module, x, w, None), dict(self.tuner.rejections))
                    self.assertIsNone(self.tuner._layout(module, torch.empty_like(x.as_subclass(torch.Tensor)), w, None))
                    bias = torch.empty(512, dtype=x.dtype)[::2]
                    self.assertIsNone(self.tuner._layout(module, x, w, bias))
                    module._full_precision_mm = True
                    self.assertIsNone(self.tuner._layout(module, x, w, None))

    def test_direct_backend_receives_unchanged_storage_and_scales(self):
        for fmt in self.formats():
            x, w = prepared(fmt), prepared(fmt, 256)
            bias = torch.zeros(256, dtype=x.dtype)
            result = torch.zeros(512, 256, dtype=x.dtype)
            seen = []
            def impl(**kwargs):
                seen.append(kwargs)
                return result
            impl.__module__ = 'comfy_kitchen.backends.cuda'
            self.registry.get_implementation.return_value = impl
            native = Mock(side_effect=AssertionError('unexpected native call'))
            self.assertIs(self.tuner._run(('block_tensorcore', (fmt, 'cuda')), native, x, w, bias), result)
            call = self.registry.get_implementation.call_args
            self.assertEqual(call.args, (gemm._BLOCK_FORMATS[fmt][1],))
            self.assertEqual(call.kwargs['backend'], 'cuda')
            args = seen[0]
            self.assertIs(args['a'], x._qdata)
            self.assertIs(args['b'], w._qdata)
            self.assertIs(args['bias'], bias)
            self.assertEqual(args['out_dtype'], x.dtype)
            if fmt == 'nvfp4':
                self.assertIs(args['tensor_scale_a'], x._params.scale)
                self.assertIs(args['tensor_scale_b'], w._params.scale)
                self.assertIs(args['block_scale_a'], x._params.block_scale)
                self.assertIs(args['block_scale_b'], w._params.block_scale)
            else:
                self.assertIs(args['block_scale_a'], x._params.scale)
                self.assertIs(args['block_scale_b'], w._params.scale)

    def test_modern_eager_candidate_uses_native_torch_not_emulation(self):
        scaling = SimpleNamespace(BlockWise1x32='block32', BlockWise1x16='block16', TensorWise='tensor')
        swizzle = SimpleNamespace(SWIZZLE_32_4_4='swizzle', NO_SWIZZLE='none')
        for fmt in self.formats():
            if fmt == 'nvfp4' and not hasattr(torch, 'float4_e2m1fn_x2'):
                continue
            x, w = prepared(fmt), prepared(fmt, 256)
            result = torch.zeros(512, 256, dtype=x.dtype)
            def old_emulated_backend(**kwargs):
                raise AssertionError('dequantization backend must not run')
            old_emulated_backend.__module__ = 'comfy_kitchen.backends.eager.quantization'
            self.registry.get_implementation.return_value = old_emulated_backend
            with (patch.object(torch.nn.functional, 'ScalingType', scaling, create=True),
                  patch.object(torch.nn.functional, 'SwizzleType', swizzle, create=True),
                  patch.object(torch.nn.functional, 'scaled_mm', return_value=result, create=True) as direct):
                self.assertTrue(gemm._block_backend_available(fmt, 'eager'))
                self.assertIs(self.tuner._run(('block_tensorcore', (fmt, 'eager')), None, x, w, None), result)
            args, kwargs = direct.call_args
            self.assertEqual(args[0].data_ptr(), x._qdata.data_ptr())
            self.assertEqual(args[1].data_ptr(), w._qdata.data_ptr())
            self.assertEqual(args[1].shape, w._qdata.t().shape)
            self.assertEqual(kwargs['output_dtype'], x.dtype)
            self.assertFalse(kwargs['use_fast_accum'])
            if fmt == 'mxfp8':
                self.assertIs(kwargs['scale_a'], x._params.scale)
                self.assertIs(kwargs['scale_b'], w._params.scale)
                self.assertEqual(kwargs['scale_recipe_a'], 'block32')
            else:
                self.assertEqual(args[0].dtype, torch.float4_e2m1fn_x2)
                self.assertEqual(kwargs['scale_a'][0].data_ptr(), x._params.block_scale.data_ptr())
                self.assertIs(kwargs['scale_a'][1], x._params.scale)
                self.assertEqual(kwargs['scale_recipe_a'], ['block16', 'tensor'])

    def test_missing_or_unrecognized_backend_falls_back(self):
        x, w = prepared('nvfp4'), prepared('nvfp4', 256)
        key = ('nvfp4', self.state, None)
        plan = ('block_tensorcore', ('nvfp4', 'cuda'))
        for error in (TypeError('old API'), None):
            self.tuner.plans[key] = plan
            self.tuner.validated[('layer', key)] = True
            self.registry.get_implementation.side_effect = error
            self.registry.get_implementation.return_value = lambda **kwargs: None
            native = Mock(return_value='native')
            with (patch.object(self.tuner, '_layout', return_value=key),
                  patch.object(self.tuner, '_room', return_value=True)):
                self.assertEqual(self.tuner('layer', None, native, x, w, None), 'native')
            self.assertFalse(self.tuner.validated[('layer', key)])
            native.assert_called_once()

    def test_fatal_error_not_hidden(self):
        x, w = prepared('nvfp4'), prepared('nvfp4', 256)
        self.registry.get_implementation.side_effect = RuntimeError('CUDA illegal memory access')
        with self.assertRaisesRegex(RuntimeError, 'illegal memory access'):
            self.tuner._run(('block_tensorcore', ('nvfp4', 'cuda')), None, x, w, None)

    def test_block_candidate_requires_exact_output(self):
        x, w = prepared('nvfp4'), prepared('nvfp4', 256)
        ref = torch.ones(512, 256, dtype=x.dtype)
        plan = ('block_tensorcore', ('nvfp4', 'cuda'))
        with patch.object(self.tuner, '_run', return_value=ref.clone()):
            self.assertTrue(self.tuner._validate(plan, None, x, w, None, ref))
        with patch.object(self.tuner, '_run', return_value=ref + 1):
            self.assertFalse(self.tuner._validate(plan, None, x, w, None, ref))


class RealBlackwellTests(unittest.TestCase):
    @torch.no_grad()
    def _check(self, fmt):
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest('NVIDIA CUDA required')
        device = torch.device('cuda:0')
        if torch.cuda.get_device_capability(device) < (10, 0):
            self.skipTest('native block GEMM requires Blackwell SM100+')
        try:
            from comfy_kitchen import registry
            from comfy_kitchen.tensor import QuantizedTensor
        except ImportError:
            self.skipTest('comfy-kitchen unavailable')
        if gemm._registry_state(registry) is None:
            self.skipTest('compatible registry unavailable')
        if fmt == 'mxfp8' and not hasattr(torch, 'float8_e8m0fnu'):
            self.skipTest('MXFP8 scale dtype unavailable')
        if torch.cuda.mem_get_info(device)[0] < 2 * 1024**3:
            self.skipTest('insufficient VRAM for GEMM probe')
        layout = gemm._BLOCK_FORMATS[fmt][0]
        x = QuantizedTensor.from_float(torch.randn(1024, 512, device=device, dtype=torch.bfloat16), layout)
        w = QuantizedTensor.from_float(torch.randn(512, 512, device=device, dtype=torch.bfloat16), layout)
        module = torch.nn.Linear(4, 4, bias=False)
        module.quant_format = fmt
        tuner = gemm.GemmTuner(device, QuantizedTensor, registry, None)
        native = torch.nn.functional.linear
        key = tuner._layout(module, x, w, None)
        self.assertIsNotNone(key, dict(tuner.rejections))
        candidates = tuner._candidates(key, x, w)
        if not candidates:
            self.skipTest('no registered native block GEMM implementation')
        ref = native(x, w, None)
        for _ in range(2):
            self.assertTrue(gemm._exact(ref, tuner(fmt, module, native, x, w, None)))
        self.assertGreater(tuner.probes, 0, dict(tuner.rejections))

    def test_real_mxfp8(self):
        self._check('mxfp8')

    def test_real_nvfp4(self):
        self._check('nvfp4')


if __name__ == '__main__':
    unittest.main()
