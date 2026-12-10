# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import sys
import threading
from dataclasses import dataclass
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'nodes'))
import GPUOptimizer as g
from gpu_optimizer import memory_scheduler as memory
from gpu_optimizer import quantized_gemm as gemm
from gpu_optimizer import runtime_profile as profile
if __package__:
    from .test_gpu_optimizer_legacy import Model, fake_modules
else:
    from test_gpu_optimizer_legacy import Model, fake_modules


class GemmTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device('cuda:0')
        self.tuner = gemm.GemmTuner(self.device, type(None), None, None, 'owner')
        self.x = torch.ones(8, 4)
        self.w = torch.ones(3, 4)
        self.module = torch.nn.Linear(4, 3, bias=False)
        self.native = lambda x, w, b: torch.nn.functional.linear(x, w, b)
        self.key = ('float', None, None)
        self.plan = ('split', 4)

    def test_probe_details_are_debug_only(self):
        ref = self.native(self.x, self.w, None)
        times = iter((2., 2., 2., 3.))
        with (patch.object(self.tuner, '_run', return_value=ref),
              patch.object(gemm, '_timed', side_effect=lambda fn, d: (fn(), next(times))),
              self.assertLogs('GPUOptimizer', level='DEBUG') as logs):
            with gemm.scope(self.tuner):
                self.assertIsNone(self.tuner._probe(self.key, self.native, self.x,
                                                    self.w, None, ref, (self.plan,)))
        details = [record for record in logs.records if record.levelname == 'DEBUG']
        info = [record.getMessage() for record in logs.records if record.levelname == 'INFO']
        self.assertTrue(any('GEMM candidates:' in record.getMessage() for record in details))
        self.assertTrue(any('GEMM probe outcomes:' in record.getMessage() for record in details))
        self.assertTrue(any('GEMM float M=' in record.getMessage() for record in details))
        self.assertTrue(any(record.getMessage().startswith('[GPU Optimizer] GEMM:') for record in details))
        self.assertFalse(info)
        self.assertFalse(any('GEMM candidates:' in message or 'GEMM probe outcomes:' in message
                             or 'GEMM float M=' in message for message in info))

    def test_partition_preserves_shape_and_values(self):
        x = self.x.reshape(2, 4, 4)
        out = gemm._split_rows(self.native, x, self.w, None, 3)
        self.assertTrue(torch.equal(out, self.native(x, self.w, None)))

    def test_timing_accepts_only_exact_faster_candidate(self):
        ref = self.native(self.x, self.w, None)
        for valid, speed, expected in ((True, 1.0, self.plan), (False, 1.0, None), (True, 1.95, None)):
            with self.subTest(valid=valid, speed=speed):
                times = iter((2., 2., 2., speed, speed, 2., 2., speed, 2.))
                with (patch.object(self.tuner, '_candidates', return_value=(self.plan,)),
                      patch.object(self.tuner, '_run', return_value=ref if valid else ref + 1),
                      patch.object(gemm, '_timed', side_effect=lambda fn, d: (fn(), next(times)))):
                    result = self.tuner._probe(self.key, self.native, self.x, self.w, None, ref)
                self.assertEqual(result, expected)

    def test_fastest_qualifying_candidate_selected(self):
        ref = self.native(self.x, self.w, None)
        plans = (("split", 4), ("split", 2))
        # Second plan is 5% faster than the first, but both beat native by
        # over 10%. The speed threshold belongs to native, not the last winner.
        timings = iter((2., 2., 2., 1.6, 1.6, 2., 2., 1.52, 1.52, 2., 2., 1.52, 2.))
        with (patch.object(self.tuner, "_run", return_value=ref),
              patch.object(gemm, "_timed", side_effect=lambda fn, d: (fn(), next(timings)))):
            self.assertEqual(self.tuner._probe(self.key, self.native, self.x, self.w, None, ref, plans), plans[1])

    def test_slow_candidate_skips_comparison_and_repeat(self):
        ref = self.native(self.x, self.w, None)
        times = iter((1., 1., 1., 1.2))
        with (patch.object(self.tuner, "_run", return_value=ref) as run,
              patch.object(gemm, "_exact") as compare,
              patch.object(gemm, "_timed", side_effect=lambda fn, d: (fn(), next(times)))):
            self.assertIsNone(self.tuner._probe(self.key, self.native, self.x, self.w, None,
                                                ref, (self.plan,)))
        self.assertEqual(run.call_count, 2)  # warm-up and one screened sample
        compare.assert_not_called()

    def test_probe_wall_budget_preserves_native_and_resets_per_scope(self):
        self.tuner.probe_seconds = gemm._MAX_PROBE_SECONDS
        with (patch.object(self.tuner, "_layout", return_value=self.key),
              patch.object(self.tuner, "_candidates", return_value=()) as candidates):
            self.tuner("a", self.module, self.native, self.x, self.w, None)
            candidates.assert_not_called()
            self.assertEqual(self.tuner.rejections["probe-time-budget"], 1)
            with gemm.scope(self.tuner):
                self.tuner("a", self.module, self.native, self.x, self.w, None)
            candidates.assert_called_once()

    def test_flatten_candidate_preserves_strided_batch(self):
        x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).transpose(0, 1)
        self.assertFalse(x.is_contiguous())
        plans = self.tuner._candidates(self.key, x, self.w)
        self.assertIn(("flatten", 0), plans)
        self.assertTrue(torch.equal(self.tuner._run(("flatten", 0), self.native, x, self.w, None),
                                    self.native(x, self.w, None)))

    def test_per_layer_validation_and_cached_dispatch(self):
        self.tuner.plans[self.key] = self.plan
        reference = self.native(self.x, self.w, None)
        with (patch.object(self.tuner, '_layout', return_value=self.key),
              patch.object(self.tuner, '_room', return_value=True),
              patch.object(self.tuner, '_run', return_value=reference.clone()) as run):
            for path in ('a', 'b', 'a', 'b'):
                self.assertTrue(torch.equal(self.tuner(path, self.module, self.native, self.x, self.w, None), reference))
            self.assertEqual(self.tuner.validations, 2)
            self.assertEqual(self.tuner.calls, 2)
            self.assertEqual(run.call_count, 2)

    def test_cached_error_falls_back_but_fatal_propagates(self):
        self.tuner.plans[self.key] = self.plan
        self.tuner.validated[('a', self.key)] = True
        with (patch.object(self.tuner, '_layout', return_value=self.key),
              patch.object(self.tuner, '_room', return_value=True),
              patch.object(self.tuner, '_run', side_effect=torch.cuda.OutOfMemoryError('out of memory'))):
            out = self.tuner('a', self.module, self.native, self.x, self.w, None)
        self.assertTrue(torch.equal(out, self.native(self.x, self.w, None)))
        self.assertFalse(self.tuner.validated[('a', self.key)])
        self.tuner.validated[('a', self.key)] = True
        with (patch.object(self.tuner, '_layout', return_value=self.key),
              patch.object(self.tuner, '_room', return_value=True),
              patch.object(self.tuner, '_run', side_effect=RuntimeError('illegal memory access'))):
            with self.assertRaisesRegex(RuntimeError, 'illegal memory access'):
                self.tuner('a', self.module, self.native, self.x, self.w, None)

    def test_no_candidates_are_cached(self):
        with (patch.object(self.tuner, '_layout', return_value=self.key),
              patch.object(self.tuner, '_candidates', return_value=()) as candidates):
            for _ in range(2):
                self.tuner('a', self.module, self.native, self.x, self.w, None)
        candidates.assert_called_once()
        self.assertIsNone(self.tuner.plans[self.key])

    def test_backend_candidates_and_external_override(self):
        registry = Mock()
        state = (('cuda', 'triton', 'eager'), frozenset(('cuda', 'triton', 'eager')), frozenset(), None)
        registry.selection_state.return_value = state
        registry.list_backends.return_value = {name: {'available': True, 'disabled': False, 'capabilities': ['int8_linear']} for name in state[0]}
        self.tuner.registry = registry
        self.assertEqual(gemm._registry_state(registry), state)
        self.assertEqual(self.tuner._candidates(('int8_tensorwise', state), self.x), (('backend', 'triton'),))
        x = torch.empty(4096, 8)
        self.assertEqual(self.tuner._candidates(('int8_tensorwise', state), x), (('backend', 'triton'), ('split', 2048), ('split', 1024)))
        registry.selection_state.return_value = (*state[:-1], 'triton')
        self.assertIsNone(gemm._registry_state(registry))

    def test_fast_hardware_candidates_preserve_quantized_layout(self):
        registry = Mock()
        names = ('cuda', 'triton', 'eager')
        state = (names, frozenset(names), frozenset(), None)
        registry.list_backends.return_value = {
            name: {'available': True, 'disabled': False,
                   'capabilities': ['int8_linear', 'int8_linear_tiled_weight']}
            for name in names}
        self.tuner.registry = registry
        self.tuner.hardware_fast = True
        weight = types.SimpleNamespace(_params=types.SimpleNamespace(tiled=False))
        self.assertEqual(self.tuner._hardware_candidates('int8_tensorwise', state, self.x, weight, (8, 6)),
                         (('int8_tensorcore', 'cuda'), ('int8_tensorcore', 'triton')))
        self.assertEqual(self.tuner._hardware_candidates('int8_tensorwise', state, self.x, weight, (7, 0)), ())
        self.assertEqual(self.tuner._hardware_candidates('float8_e4m3fn', state, self.x, weight, (8, 6)), ())

    def test_direct_int8_preserves_convrot_scale_and_storage(self):
        from contextlib import nullcontext
        params = types.SimpleNamespace(scale=torch.tensor(0.25), convrot=True,
                                       convrot_groupsize=256, tiled=True)
        weight = types.SimpleNamespace(_qdata=torch.ones(3, 4, dtype=torch.int8), _params=params)
        expected = torch.ones(8, 3)
        seen = []
        def int8_linear(x, weight, weight_scale, bias=None, out_dtype=None,
                        convrot=False, convrot_groupsize=256, weight_tiled=False):
            seen.append((weight, weight_scale, convrot, convrot_groupsize, weight_tiled, out_dtype))
            return expected
        self.tuner.registry = types.SimpleNamespace(use_backend=lambda name: nullcontext())
        with patch.dict(sys.modules, {'comfy_kitchen': types.SimpleNamespace(int8_linear=int8_linear)}):
            result = self.tuner._run(('int8_tensorcore', 'cuda'), self.native, self.x, weight, None)
        self.assertIs(result, expected)
        self.assertIs(seen[0][0], weight._qdata)
        self.assertIs(seen[0][1], params.scale)
        self.assertEqual(seen[0][2:], (True, 256, True, self.x.dtype))

    def test_scope_and_patcher_identity(self):
        self.assertTrue(self.tuner.matches(types.SimpleNamespace(patches_uuid='owner')))
        self.assertFalse(self.tuner.matches(types.SimpleNamespace(patches_uuid='changed')))
        self.assertFalse(self.tuner.matches(None))
        with gemm.scope(self.tuner):
            self.assertIs(gemm._ACTIVE.get(), self.tuner)
            with gemm.scope(self.tuner):
                self.assertIsNone(gemm._ACTIVE.get())
            with gemm.scope(None):
                self.assertIsNone(gemm._ACTIVE.get())
            self.assertIs(gemm._ACTIVE.get(), self.tuner)
        self.assertIsNone(gemm._ACTIVE.get())
        self.assertFalse(self.tuner.lock.locked())

    def test_exact_rejects_nonfinite_and_mismatch(self):
        ref = torch.ones(2, 2)
        self.assertTrue(gemm._exact(ref, ref.clone()))
        self.assertFalse(gemm._exact(ref, ref + 1))
        self.assertFalse(gemm._exact(ref, ref.half()))
        inf = torch.full((2, 2), float('inf'))
        self.assertFalse(gemm._exact(inf, inf))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    @torch.no_grad()
    def test_real_cuda_partition_probe(self):
        for dtype, k in ((torch.float16, 512), (torch.bfloat16, 512), (torch.float32, 96)):
            with self.subTest(dtype=dtype, k=k):
                x = torch.randn(3072, k, device=self.device, dtype=dtype)
                w = torch.randn(512, k, device=self.device, dtype=dtype)
                reference = self.native(x, w, None)
                tuner = gemm.GemmTuner(self.device, type(None), None, None)
                out = tuner('cuda', self.module, self.native, x, w, None)
                self.assertTrue(torch.equal(out, reference))
                out = tuner('cuda', self.module, self.native, x, w, None)
                self.assertTrue(torch.equal(out, reference))
                self.assertGreater(tuner.probes, 0, dict(tuner.rejections))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.no_grad()
    def test_real_native_int8_partition(self):
        try:
            from comfy_kitchen import registry
            from comfy_kitchen.tensor import QuantizedTensor
        except ImportError:
            self.skipTest("comfy-kitchen unavailable")
        if gemm._registry_state(registry) is None or torch.cuda.get_device_capability(self.device) < (7, 5):
            self.skipTest("compatible native INT8 registry or hardware unavailable")
        if torch.cuda.mem_get_info(self.device)[0] < 1024**3:
            self.skipTest("insufficient free VRAM for GEMM probe")
        x = torch.randn(3072, 512, device=self.device, dtype=torch.bfloat16)
        w = torch.randn(512, 512, device=self.device, dtype=torch.bfloat16)
        weight = QuantizedTensor.from_float(w, "TensorWiseINT8Layout")
        module = torch.nn.Linear(4, 3, bias=False)
        module.quant_format = "int8_tensorwise"
        tuner = gemm.GemmTuner(self.device, QuantizedTensor, registry, None)
        reference = self.native(x, weight, None)
        out = tuner("int8", module, self.native, x, weight, None)
        self.assertTrue(torch.equal(out, reference))
        out = tuner("int8", module, self.native, x, weight, None)
        self.assertTrue(torch.equal(out, reference))
        self.assertGreater(tuner.probes, 0, dict(tuner.rejections))

    def test_legacy_registry_snapshot(self):
        cls = type("BackendRegistry", (), {"__module__": "comfy_kitchen.registry"})
        registry = cls()
        registry._priority = ["cuda", "triton", "eager"]
        registry._backends = {name: object() for name in registry._priority}
        registry._disabled = {"eager"}
        registry._thread_local = threading.local()
        state = gemm._registry_state(registry)
        self.assertEqual(state, (("cuda", "triton", "eager"),
                                 frozenset(registry._backends), frozenset({"eager"}), None))
        registry._thread_local.backend_override = "triton"
        self.assertIsNone(gemm._registry_state(registry))
        del registry._thread_local.backend_override
        registry._disabled.add("triton")
        self.assertNotEqual(state, gemm._registry_state(registry))
        self.assertIsNone(gemm._registry_state(types.SimpleNamespace(**vars(registry))))

    @torch.no_grad()
    def test_legacy_int8_prepared_layout_reaches_probe(self):
        class FakeQuant(torch.Tensor):
            pass
        cls = type("BackendRegistry", (), {"__module__": "comfy_kitchen.registry"})
        registry = cls()
        registry._priority = ["cuda", "eager"]
        registry._backends = {name: object() for name in registry._priority}
        registry._disabled = set()
        registry._thread_local = threading.local()
        registry.list_backends = lambda: {"cuda": {"available": True, "capabilities": ["int8_linear"]}}
        params_cls = type("Params", (), {"__module__": "comfy_kitchen.tensor.int8"})
        params = params_cls()
        params.orig_dtype, params.scale = torch.bfloat16, torch.tensor(0.1)
        x = torch.empty(3072, 256, dtype=torch.bfloat16)
        weight = torch.Tensor._make_subclass(FakeQuant, torch.empty(256, 256, dtype=torch.bfloat16), False)
        weight._qdata = torch.empty(256, 256, dtype=torch.int8)
        weight._params = params
        weight._layout_cls = "TensorWiseINT8Layout"
        self.module.quant_format = "int8_tensorwise"
        tuner = gemm.GemmTuner(torch.device("cpu"), FakeQuant, registry, None)
        with patch.object(gemm, "_capturing", return_value=False):
            key = tuner._layout(self.module, x, weight, None)
            self.assertIsNotNone(key, dict(tuner.rejections))
            self.assertIn(("split", 2048), tuner._candidates(key, x))
            registry._thread_local.backend_override = "cuda"
            self.assertIsNone(tuner._layout(self.module, x, weight, None))
        self.assertEqual(tuner.rejections["registry-or-backend-override"], 1)

    @torch.no_grad()
    def test_native_fp8_hardware_gate(self):
        class FakeQuant(torch.Tensor):
            pass
        @dataclass(frozen=True)
        class Params:
            orig_shape: tuple
            scale: torch.Tensor
            orig_dtype: torch.dtype = torch.bfloat16
        Params.__module__ = "comfy_kitchen.tensor.fp8"
        def make(shape):
            tensor = torch.Tensor._make_subclass(FakeQuant, torch.empty(shape, dtype=torch.bfloat16), False)
            tensor._qdata = torch.zeros(shape, dtype=torch.float8_e4m3fn)
            tensor._params = Params(shape, torch.tensor(0.1))
            tensor._layout_cls = "TensorCoreFP8Layout"
            return tensor
        registry = Mock()
        registry.selection_state.return_value = (("cuda",), frozenset({"cuda"}), frozenset(), None)
        x, w = make((3072, 256)), make((256, 256))
        self.module.quant_format = "float8_e4m3fn"
        tuner = gemm.GemmTuner(torch.device("cpu"), FakeQuant, registry, None)
        with (patch.object(gemm, "_capturing", return_value=False),
              patch.object(gemm, "_capability", return_value=(8, 6)) as capability):
            self.assertIsNone(tuner._layout(self.module, x, w, None))
            self.assertEqual(tuner.rejections["fp8-hardware"], 1)
            capability.return_value = (8, 9)
            key = tuner._layout(self.module, x, w, None)
            self.assertIsNotNone(key, dict(tuner.rejections))
            self.assertIn(("split", 2048), tuner._candidates(key, x))

    @torch.no_grad()
    def test_large_video_matrix_eligible_and_partition_candidates(self):
        # Meta tensors check the real H3-sized geometry without allocating VRAM.
        device = torch.device("meta")
        tuner = gemm.GemmTuner(device, type(None), None, None)
        x = torch.empty(36720, 4096, device=device, dtype=torch.bfloat16)
        w = torch.empty(4096, 4096, device=device, dtype=torch.bfloat16)
        with patch.object(gemm, "_capturing", return_value=False):
            key = tuner._layout(self.module, x, w, None)
        self.assertIsNotNone(key, dict(tuner.rejections))
        self.assertIn(("split", 8192), tuner._candidates(key, x))
        self.assertIn(("split", 18432), tuner._candidates(key, x, w))
        self.assertIn(("split", 9216), tuner._candidates(key, x, w))
        self.assertLessEqual(len(tuner._candidates(key, x, w)), gemm._MAX_SPLIT_CANDIDATES)

    @torch.no_grad()
    def test_large_output_has_dynamic_admission(self):
        mib = 1024**2
        device = torch.device("meta")
        x = torch.empty(19380, 7168, device=device, dtype=torch.bfloat16)
        w = torch.empty(28672, 7168, device=device, dtype=torch.bfloat16)
        tuner = gemm.GemmTuner(device, type(None), None, None)
        with patch.object(gemm, "_capturing", return_value=False):
            key = tuner._layout(self.module, x, w, None)
        self.assertIsNotNone(key, dict(tuner.rejections))
        self.assertGreater(x.shape[0] * w.shape[0] * x.element_size(), 768 * mib)
        full = gemm._memory_required(x, w)
        split = gemm._memory_required(x, w, ("split", 2048))
        self.assertGreater(split, full)
        self.assertLess(split, gemm._memory_required(x, w, ("split", 8192)))
        with (patch.object(torch.cuda, "mem_get_info", return_value=(6 * 1024 * mib, 24 * 1024 * mib)) as info,
              patch.object(torch.cuda, "memory_reserved", return_value=2 * 1024 * mib),
              patch.object(torch.cuda, "memory_allocated", return_value=1024 * mib)):
            self.assertTrue(tuner._room(x, w, ("split", 2048)))
            info.return_value = (512 * mib, 24 * 1024 * mib)
            self.assertFalse(tuner._room(x, w, ("split", 2048)))
        self.assertEqual(gemm._available_budget(0, 24 * 1024 * mib, 8 * 1024 * mib, 0), 256 * mib)

    def test_memory_admits_individual_candidates(self):
        x, w = self.x, self.w
        plans = (("split", 4), ("split", 2))
        budget = gemm._memory_required(x, w, plans[1])
        def room(*args, **kwargs):
            self.tuner.last_budget = (gemm._memory_required(x, w), budget)
            return True
        with (patch.object(self.tuner, "_layout", return_value=self.key),
              patch.object(self.tuner, "_candidates", return_value=plans),
              patch.object(self.tuner, "_room", side_effect=room),
              patch.object(self.tuner, "_probe", return_value=None) as probe):
            self.tuner("layer", self.module, self.native, x, w, None)
        self.assertEqual(probe.call_args.args[-1], (plans[1],))

    @torch.no_grad()
    def test_higher_rank_and_noncontiguous_layout(self):
        device = torch.device("cpu")
        tuner = gemm.GemmTuner(device, type(None), None, None)
        x = torch.ones(2, 4, 128, 256, dtype=torch.bfloat16).transpose(1, 2)
        w = torch.ones(256, 256, dtype=torch.bfloat16)
        self.assertFalse(x.is_contiguous())
        with patch.object(gemm, "_capturing", return_value=False):
            key = tuner._layout(self.module, x, w, None)
            contiguous = tuner._layout(self.module, x.contiguous(), w, None)
        self.assertIsNotNone(key, dict(tuner.rejections))
        self.assertNotEqual(key, contiguous)
        out = gemm._split_rows(self.native, x, w, None, 128)
        self.assertTrue(torch.equal(out, self.native(x, w, None)))

    def test_exact_chunked_and_signed_zero(self):
        x = torch.ones(2, 8, dtype=torch.bfloat16)
        with patch.object(gemm, "_COMPARE_ELEMENTS", 4):
            self.assertTrue(gemm._exact(x, x.clone()))
            y = x.clone()
            y[-1, -1] = 2
            self.assertFalse(gemm._exact(x, y))
            y[-1, -1] = float("nan")
            self.assertFalse(gemm._exact(y, y.clone()))
            self.assertFalse(gemm._exact(torch.tensor([0.]), torch.tensor([-0.])))

    def test_cached_plan_respects_dynamic_memory_pressure(self):
        self.tuner.plans[self.key] = self.plan
        self.tuner.validated[("a", self.key)] = True
        with (patch.object(self.tuner, "_layout", return_value=self.key),
              patch.object(self.tuner, "_room", return_value=False),
              patch.object(self.tuner, "_run") as run):
            result = self.tuner("a", self.module, self.native, self.x, self.w, None)
        self.assertTrue(torch.equal(result, self.native(self.x, self.w, None)))
        run.assert_not_called()
        self.assertTrue(self.tuner.validated[("a", self.key)])
        self.assertEqual(self.tuner.rejections["dispatch-memory"], 1)

    @torch.no_grad()
    def test_layout_diagnostics_distinguish_rank_and_dtype(self):
        tuner = gemm.GemmTuner(torch.device("cpu"), type(None), None, None)
        self.assertIsNone(tuner._layout(self.module, torch.ones(256), torch.ones(256, 256), None))
        self.assertIsNone(tuner._layout(self.module, torch.ones(512, 256, dtype=torch.float64),
                                        torch.ones(256, 256, dtype=torch.float64), None))
        self.assertEqual(tuner.rejections["tensor-rank"], 1)
        self.assertEqual(tuner.rejections["tensor-dtype"], 1)
        self.assertIn("input=(256,)", tuner.examples["tensor-rank"])

    def test_split_geometry_varies_with_dimensions_and_architecture(self):
        a = gemm._split_sizes(19380, 5376, 7168, 2, (8, 6))
        b = gemm._split_sizes(19380, 28672, 7168, 2, (8, 6))
        c = gemm._split_sizes(19380, 5376, 7168, 2, (9, 0))
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertTrue(all(size % 128 == 0 for size in a))
        self.assertTrue(all(size % 256 == 0 for size in c))

    @torch.no_grad()
    def test_diagnostics_and_capture_guard(self):
        device = torch.device("cpu")
        tuner = gemm.GemmTuner(device, type(None), None, None)
        x = torch.empty(512, 256, dtype=torch.bfloat16)
        w = torch.empty(256, 256, dtype=torch.bfloat16)
        with patch.object(gemm, "_capturing", return_value=True):
            self.assertIsNone(tuner._layout(self.module, x, w, None))
        self.assertEqual(tuner.rejections["cuda-capture"], 1)
        tuner.prefetch = types.SimpleNamespace(malloc_graph_recording=lambda: True)
        with patch.object(gemm, "_capturing", return_value=False):
            self.assertIsNone(tuner._layout(self.module, x, w, None))
        self.assertEqual(tuner.graph_skips, 1)
        self.assertEqual(tuner.rejections["native-allocation-graph"], 1)
        with self.assertLogs("GPUOptimizer", level="DEBUG") as logs:
            with gemm.scope(tuner):
                tuner._reject("probe-memory")
        self.assertIn("GEMM native reasons: probe-memory=1", " ".join(logs.output))
        self.assertNotIn("cuda-capture=1", " ".join(logs.output))

    def test_late_native_measurement_prevents_cold_false_win(self):
        ref = self.native(self.x, self.w, None)
        # A cold reference looks slower. Once warmed, native beats the candidate.
        times = iter((23.892, 23.8, 23.7, 20.955, 20.9, 18.431))
        with (patch.object(self.tuner, "_run", return_value=ref),
              patch.object(gemm, "_timed", side_effect=lambda fn, d: (fn(), next(times)))):
            self.assertIsNone(self.tuner._probe(self.key, self.native, self.x, self.w, None,
                                                ref, (self.plan,)))
        self.assertIsNone(self.tuner.plans[self.key])

    def test_final_confirmation_rejects_unstable_winner(self):
        ref = self.native(self.x, self.w, None)
        times = iter((2., 2., 2., 1.5, 1.5, 2., 2., 2.1, 2.))
        with (patch.object(self.tuner, "_run", return_value=ref),
              patch.object(gemm, "_timed", side_effect=lambda fn, d: (fn(), next(times)))):
            self.assertIsNone(self.tuner._probe(self.key, self.native, self.x, self.w, None,
                                                ref, (self.plan,)))

    @torch.no_grad()
    def test_h3_fp32_narrow_projection_admission_and_precision_key(self):
        device = torch.device("meta")
        tuner = gemm.GemmTuner(device, type(None), None, None)
        x = torch.empty(18870, 96, dtype=torch.float32, device=device)
        w = torch.empty(5376, 96, dtype=torch.float32, device=device)
        with (patch.object(gemm, "_capturing", return_value=False),
              patch.object(gemm, "_precision_policy", return_value=("highest",)) as policy):
            key = tuner._layout(self.module, x, w, None)
            self.assertIsNotNone(key, dict(tuner.rejections))
            self.assertEqual(key[0], "float")
            self.assertTrue(tuner._candidates(key, x, w))
            policy.return_value = ("high",)
            self.assertNotEqual(key, tuner._layout(self.module, x, w, None))
            self.assertIsNone(tuner._layout(self.module, x, w.half(), None))

    def test_streamed_split_validates_all_rows_and_tail(self):
        x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        ref = self.native(x, self.w, None)
        with patch.object(gemm, "_split_rows", side_effect=AssertionError("full output allocated")):
            self.assertTrue(gemm._validate_split(self.native, x, self.w, None, 4, ref))
            wrong = ref.clone()
            wrong[-1, -1, -1] += 1
            self.assertFalse(gemm._validate_split(self.native, x, self.w, None, 4, wrong))
            self.assertFalse(gemm._validate_split(self.native, x, self.w, None, 4, ref.half()))
            nonfinite = ref.clone()
            nonfinite[-1, -1, -1] = float("nan")
            self.assertFalse(gemm._validate_split(self.native, x, self.w, None, 4, nonfinite))

    def test_streamed_validation_budget_reduces_full_output_only(self):
        x = torch.empty(19380, 5376, dtype=torch.bfloat16, device="meta")
        w = torch.empty(21504, 5376, dtype=torch.bfloat16, device="meta")
        plan = ("split", 8192)
        full = gemm._memory_required(x, w, plan)
        streamed = gemm._memory_required(x, w, plan, stream_validation=True)
        self.assertEqual(full - streamed, 19380 * 21504 * 2)
        other = ("backend", "cuda")
        self.assertEqual(gemm._memory_required(x, w, other),
                         gemm._memory_required(x, w, other, stream_validation=True))
        self.assertEqual(gemm._memory_required(x, w, plan, validation=False),
                         gemm._memory_required(x, w, plan, validation=False, stream_validation=True))

    def test_similar_geometry_hint_never_reuses_execution_plan(self):
        x = torch.empty(19380, 96, device="meta")
        other = torch.empty(19381, 96, device="meta")
        w = torch.empty(5376, 96, device="meta")
        plans = (("split", 9728), ("split", 4864), ("split", 8192), ("split", 2432))
        self.tuner._remember_hint(self.key, x, w,
                                  [(4., plans[0]), (3., plans[1]), (2., plans[2]), (5., plans[3])])
        self.assertEqual(self.tuner._hint_candidates(self.key, other, w, plans), (plans[2], plans[1]))
        self.assertEqual(self.tuner.plans, {})
        self.assertEqual(self.tuner.validated, {})
        self.assertEqual(self.tuner._hint_candidates(self.key, torch.empty(20000, 96, device="meta"), w, plans), plans)

    def test_hint_path_still_probes_new_exact_key(self):
        plans = (("split", 4), ("split", 2), ("split", 3))
        self.tuner._remember_hint(self.key, self.x, self.w,
                                  [(1., plans[0]), (2., plans[1]), (3., plans[2])])
        new_key = (*self.key, "new-exact-shape")
        with (patch.object(self.tuner, "_layout", return_value=new_key),
              patch.object(self.tuner, "_room", return_value=True),
              patch.object(self.tuner, "_candidates", return_value=plans),
              patch.object(self.tuner, "_probe", return_value=None) as probe):
            self.tuner("layer", self.module, self.native, self.x, self.w, None)
        self.assertEqual(probe.call_args.args[0], new_key)
        self.assertEqual(probe.call_args.args[-1], plans[:2])
        self.assertEqual(self.tuner.validated, {})

    def test_exact_native_plan_skips_repeated_probes(self):
        self.tuner.plans[self.key] = None
        with (patch.object(self.tuner, "_layout", return_value=self.key),
              patch.object(self.tuner, "_probe") as probe,
              patch.object(self.tuner, "_candidates") as candidates):
            for _ in range(3):
                self.tuner("a", self.module, self.native, self.x, self.w, None)
            probe.assert_not_called()
            candidates.assert_not_called()
        self.assertEqual(self.tuner.rejections["native-plan"], 3)

    def test_fp8_partition_preserves_codes_and_scale(self):
        @dataclass(frozen=True)
        class Params:
            orig_shape: tuple
            scale: torch.Tensor
            orig_dtype: torch.dtype = torch.bfloat16

        Params.__module__ = "comfy_kitchen.tensor.fp8"

        class Codes:
            def __init__(self, data, layout, params):
                self._qdata, self._layout_cls, self._params = data, layout, params
                self.shape = params.orig_shape

        for fmt, (layout, dtype) in gemm._FP8_FORMATS.items():
            with self.subTest(fmt=fmt):
                raw = torch.arange(24, dtype=torch.float32).reshape(6, 4).to(dtype)
                params = Params(tuple(raw.shape), torch.tensor(0.125))
                x = Codes(raw, layout, params)
                seen = []
                def native(chunk, weight, bias):
                    self.assertIs(chunk._params.scale, params.scale)
                    self.assertEqual(chunk._layout_cls, layout)
                    self.assertEqual(tuple(chunk._qdata.shape), chunk._params.orig_shape)
                    seen.append(chunk._qdata)
                    return torch.nn.functional.linear(chunk._qdata.float() * params.scale, weight, bias)
                self.assertIsNotNone(gemm._fp8_layout(x, fmt, raw.device, torch.bfloat16))
                output = gemm._split_rows(native, x, self.w, None, 2, fp8=True)
                self.assertEqual(len(seen), 3)
                self.assertTrue(torch.equal(torch.cat([v.float() for v in seen]), raw.float()))
                self.assertTrue(torch.equal(output, torch.nn.functional.linear(raw.float() * params.scale, self.w)))
                bad = Codes(raw, layout, Params(tuple(raw.shape), torch.ones(2)))
                self.assertIsNone(gemm._fp8_layout(bad, fmt, raw.device, torch.bfloat16))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.no_grad()
    def test_real_native_fp8_partition(self):
        if torch.cuda.get_device_capability(self.device) < (8, 9):
            self.skipTest("native FP8 requires SM89+")
        try:
            from comfy_kitchen import registry
            from comfy_kitchen.tensor import QuantizedTensor
        except ImportError:
            self.skipTest("comfy-kitchen unavailable")
        if gemm._registry_state(registry) is None:
            self.skipTest("compatible FP8 registry unavailable")
        if torch.cuda.mem_get_info(self.device)[0] < 1024**3:
            self.skipTest("insufficient free VRAM for GEMM probe")
        for fmt, (_, dtype) in gemm._FP8_FORMATS.items():
            with self.subTest(fmt=fmt):
                x = torch.randn(3072, 512, device=self.device, dtype=torch.bfloat16)
                w = torch.randn(512, 512, device=self.device, dtype=torch.bfloat16)
                qx = QuantizedTensor.from_float(x, "TensorCoreFP8Layout", dtype=dtype)
                qw = QuantizedTensor.from_float(w, "TensorCoreFP8Layout", dtype=dtype)
                module = torch.nn.Linear(4, 3, bias=False)
                module.quant_format = fmt
                tuner = gemm.GemmTuner(self.device, QuantizedTensor, registry, None)
                reference = self.native(qx, qw, None)
                for _ in range(2):
                    result = tuner(fmt, module, self.native, qx, qw, None)
                    self.assertTrue(torch.equal(result, reference))
                self.assertGreater(tuner.probes, 0, dict(tuner.rejections))


def native_forward(x, transformer_options=None):
    return transformer_options


native_forward.__module__ = 'comfy.ldm.minimax.model'


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.policy = memory.MemoryPolicy(torch.device('cuda:0'), None)
        self.executor = Mock(side_effect=native_forward)
        self.executor.original = native_forward
        self.options = {'prefetch_dynamic_vbars': True, 'other': object()}

    def test_hysteresis(self):
        mib = 1024**2
        with (patch.object(torch.cuda, 'mem_get_info', return_value=(600*mib, 24*1024*mib)),
              patch.object(torch.cuda, 'memory_allocated', return_value=100*mib),
              patch.object(torch.cuda, 'memory_reserved', return_value=200*mib)):
            self.assertEqual(self.policy.pressure(False), (False, 700*mib))
            self.assertEqual(self.policy.pressure(True), (True, 700*mib))

    def test_capacity_scaled_thresholds(self):
        mib = 1024**2
        for gib, expected in ((8, 512), (16, 512), (24, 512), (32, 655),
                              (48, 983), (80, 1638), (96, 1966),
                              (128, 2048), (192, 2048)):
            with self.subTest(gib=gib):
                self.assertEqual(memory._thresholds(gib*1024*mib),
                                 (expected*mib, 2*expected*mib))

    def test_thresholds_monotonic_and_bounded(self):
        mib = 1024**2
        previous = 0
        for gib in range(1, 257):
            low, high = memory._thresholds(gib*1024*mib)
            self.assertGreaterEqual(low, previous)
            self.assertGreaterEqual(low, 512*mib)
            self.assertLessEqual(low, 2048*mib)
            self.assertEqual(high, 2*low)
            previous = low

    def test_scaled_hysteresis_boundaries(self):
        mib = 1024**2
        for gib in (8, 24, 32, 80, 128):
            total = gib*1024*mib
            low, high = memory._thresholds(total)
            with (patch.object(torch.cuda, 'mem_get_info') as info,
                  patch.object(torch.cuda, 'memory_allocated', return_value=0),
                  patch.object(torch.cuda, 'memory_reserved', return_value=0)):
                for available, expected in ((low-1, (True, True)),
                                            (low, (False, True)),
                                            (high-1, (False, True)),
                                            (high, (False, False))):
                    with self.subTest(gib=gib, available=available):
                        info.return_value = (available, total)
                        self.assertEqual(self.policy.pressure(False), (expected[0], available))
                        self.assertEqual(self.policy.pressure(True), (expected[1], available))

    def test_capacity_read_from_current_device_without_extra_queries(self):
        mib = 1024**2
        with (patch.object(torch.cuda, 'mem_get_info', side_effect=(
                (600*mib, 24*1024*mib), (600*mib, 80*1024*mib))) as info,
              patch.object(torch.cuda, 'memory_allocated', return_value=100*mib),
              patch.object(torch.cuda, 'memory_reserved', return_value=100*mib)):
            self.assertEqual(self.policy.pressure(False), (False, 600*mib))
            self.assertEqual(self.policy.pressure(False), (True, 600*mib))
        self.assertEqual(info.call_count, 2)
        self.assertTrue(all(call.args == (self.policy.device,) for call in info.call_args_list))

    def test_allocator_headroom_not_double_counted(self):
        mib = 1024**2
        with (patch.object(torch.cuda, 'mem_get_info', return_value=(500*mib, 24*1024*mib)),
              patch.object(torch.cuda, 'memory_allocated', return_value=200*mib),
              patch.object(torch.cuda, 'memory_reserved', return_value=100*mib)):
            self.assertEqual(self.policy.pressure(False), (True, 500*mib))

    def test_scaled_pressure_keeps_sampler_hysteresis_and_options_local(self):
        mib = 1024**2
        total = 80*1024*mib
        low, high = memory._thresholds(total)
        available = (high, low-1, low, high-1, high)
        summary = []
        with (patch.object(memory, '_capturing', return_value=False),
              patch.object(torch.cuda, 'mem_get_info', side_effect=[(v, total) for v in available]),
              patch.object(torch.cuda, 'memory_allocated', return_value=0),
              patch.object(torch.cuda, 'memory_reserved', return_value=0),
              memory.scope(self.policy, summary)):
            results = [self.policy(self.executor, None, self.options) for _ in available]
        self.assertEqual([r['prefetch_dynamic_vbars'] for r in results],
                         [True, False, False, False, True])
        self.assertTrue(self.options['prefetch_dynamic_vbars'])
        self.assertIsNone(memory._ACTIVE.get())
        self.assertEqual(len(summary), 1)
        self.assertIn('Memory: 2 native, 3 pressure-limited', summary[0])

    def test_low_pressure_options_copy_and_native_flags(self):
        with (patch.object(memory, '_capturing', return_value=False),
              patch.object(self.policy, 'pressure', return_value=(True, 300*1024**2)) as pressure,
              memory.scope(self.policy)):
            positional = self.policy(self.executor, None, self.options)
            keyword = self.policy(self.executor, None, transformer_options=self.options)
            disabled = self.policy(self.executor, None, {'prefetch_dynamic_vbars': False})
        self.assertFalse(positional['prefetch_dynamic_vbars'])
        self.assertFalse(keyword['prefetch_dynamic_vbars'])
        self.assertIs(positional['other'], self.options['other'])
        self.assertTrue(self.options['prefetch_dynamic_vbars'])
        self.assertFalse(disabled['prefetch_dynamic_vbars'])
        self.assertEqual(pressure.call_count, 2)
        self.assertIsNone(memory._ACTIVE.get())

    def test_scope_disabled_preserves_options(self):
        with patch.object(self.policy, 'pressure') as pressure:
            self.assertIs(self.policy(self.executor, None, self.options), self.options)
        pressure.assert_not_called()

    def test_native_error_not_replayed(self):
        self.executor.side_effect = ValueError('native failure')
        with (patch.object(memory, '_capturing', return_value=False),
              patch.object(self.policy, 'pressure', return_value=(True, 0)), memory.scope(self.policy)):
            with self.assertRaisesRegex(ValueError, 'native failure'):
                self.policy(self.executor, None, self.options)
        self.executor.assert_called_once()

    def test_clear_preserves_foreign_wrappers(self):
        model = Model()
        foreign = object()
        model.add_wrapper_with_key(memory.KIND, memory.KEY, foreign)
        model.add_wrapper_with_key(memory.KIND, memory.KEY, self.policy)
        memory.clear(model)
        self.assertEqual(model.get_wrappers(memory.KIND, memory.KEY), [foreign])

    def test_native_pressure_measurement_failure(self):
        with (patch.object(memory, '_capturing', return_value=False),
              patch.object(self.policy, 'pressure', side_effect=RuntimeError('unavailable')), memory.scope(self.policy)):
            self.assertIs(self.policy(self.executor, None, self.options), self.options)


class MixedFixture:
    pass


class PreparedFixture(torch.nn.Module, MixedFixture):
    def _forward(self, input, weight, bias):
        return torch.nn.functional.linear(input, weight, bias)


PreparedFixture._forward.__module__ = "comfy.ops"


class CastBiasWeightContext:
    def __init__(self, module, input, offloadable=False):
        self.module = module
        self.module.cast_calls += 1
        self.module.offloadable = offloadable

    def __enter__(self):
        self.module.cast_active = True
        return self.module.weight, self.module.bias

    def __exit__(self, *args):
        self.module.cast_active = False


class CastFixture(torch.nn.Linear):
    def __init__(self):
        super().__init__(4, 3, bias=False)
        self.cast_calls = 0
        self.cast_active = False

    def forward_comfy_cast_weights(self, input):
        with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
            return torch.nn.functional.linear(input, weight, bias)

    def forward(self, input):
        return self.forward_comfy_cast_weights(input)


CastFixture.forward_comfy_cast_weights.__module__ = "comfy.ops"


class PatcherFixture(Model):
    def __init__(self):
        super().__init__()
        self.patches_uuid = "owner"
        self.object_patches = {}
        self.model.diffusion_model = torch.nn.Module()
        self.model.diffusion_model.proj = PreparedFixture()

    def get_model_object(self, name):
        if name in self.object_patches:
            return self.object_patches[name]
        current = self.model
        for component in name.split("."):
            current = getattr(current, component)
        return current

    def add_object_patch(self, name, value):
        self.object_patches[name] = value


class SetupTests(unittest.TestCase):
    def setUp(self):
        self.model = PatcherFixture()
        self.device = torch.device("cuda:0")
        self.ops = types.ModuleType("comfy.ops")
        self.ops.QuantizedTensor = type("FakeQuantized", (torch.Tensor,), {})
        self.ops.MixedPrecisionOp = MixedFixture
        self.prefetch = types.ModuleType("comfy.model_prefetch")
        self.prefetch.make_prefetch_queue = lambda *args: None
        self.manager = types.ModuleType("comfy.model_management")
        self.manager.NUM_STREAMS = 2
        self.manager.device_supports_non_blocking = lambda device: True
        self.kitchen = types.ModuleType("comfy_kitchen")
        self.kitchen.registry = Mock()
        self.modules = {**fake_modules, "comfy.ops": self.ops,
                        "comfy.model_prefetch": self.prefetch,
                        "comfy.model_management": self.manager, "comfy_kitchen": self.kitchen}

    def test_prepared_patch_scoped_and_cleanup(self):
        with patch.dict(sys.modules, self.modules):
            tuner, status = gemm.setup(self.model, self.device)
        self.assertIsNotNone(tuner)
        self.assertIn("1 prepared Linear targets", status)
        name = "diffusion_model.proj._forward"
        method = self.model.object_patches[name]
        x = torch.ones(4, 3)
        w = torch.ones(2, 3)
        reference = torch.nn.functional.linear(x, w)
        with patch.object(tuner, "_layout", return_value=None) as layout:
            self.assertTrue(torch.equal(method(x, w, None), reference))
            layout.assert_not_called()
            with gemm.scope(tuner):
                self.assertTrue(torch.equal(method(x, w, None), reference))
            layout.assert_called_once()
        self.model.object_patches["foreign"] = object()
        g.compute._clear_owned(self.model, "sample", "apply")
        self.assertNotIn(name, self.model.object_patches)
        self.assertIn("foreign", self.model.object_patches)

    def test_existing_patch_retained(self):
        name = "diffusion_model.proj._forward"
        foreign = object()
        self.model.object_patches[name] = foreign
        with patch.dict(sys.modules, self.modules):
            tuner, _ = gemm.setup(self.model, self.device)
        self.assertIsNone(tuner)
        self.assertIs(self.model.object_patches[name], foreign)

    @torch.no_grad()
    def test_dense_cast_target_keeps_native_context(self):
        self.ops.disable_weight_init = types.SimpleNamespace(Linear=CastFixture)
        self.ops.CastBiasWeightContext = CastBiasWeightContext
        dense = CastFixture()
        self.model.model.diffusion_model.dense = dense
        with patch.dict(sys.modules, self.modules):
            tuner, status = gemm.setup(self.model, self.device)
        self.assertIn("2 prepared Linear targets", status)
        method = self.model.object_patches["diffusion_model.dense.forward_comfy_cast_weights"]
        x = torch.ones(8, 4)
        reference = torch.nn.functional.linear(x, dense.weight, dense.bias)
        self.assertTrue(torch.equal(method(x), reference))
        self.assertEqual(dense.cast_calls, 1)
        self.assertFalse(dense.cast_active)

        def layout(*args):
            self.assertTrue(dense.cast_active)
            self.assertTrue(dense.offloadable)
            return None

        with patch.object(tuner, "_layout", side_effect=layout) as check:
            with gemm.scope(tuner):
                self.assertTrue(torch.equal(method(x), reference))
                dense.comfy_force_forward = True
                self.assertTrue(torch.equal(method(x), reference))
            check.assert_called_once()
        self.assertEqual(dense.cast_calls, 3)
        self.assertFalse(dense.cast_active)
        g.compute._clear_owned(self.model, "sample", "apply")
        self.assertNotIn("diffusion_model.dense.forward_comfy_cast_weights", self.model.object_patches)

    def test_dense_custom_cast_override_is_not_patched(self):
        class Custom(CastFixture):
            def forward_comfy_cast_weights(self, input):
                return super().forward_comfy_cast_weights(input)
        self.ops.disable_weight_init = types.SimpleNamespace(Linear=CastFixture)
        self.ops.CastBiasWeightContext = CastBiasWeightContext
        self.model.model.diffusion_model.dense = Custom()
        with patch.dict(sys.modules, self.modules):
            tuner, status = gemm.setup(self.model, self.device)
        self.assertIn("1 prepared Linear targets", status)
        self.assertNotIn("diffusion_model.dense.forward_comfy_cast_weights", self.model.object_patches)

    def test_native_dynamic_prefetch_setup(self):
        self.model.dynamic = True
        wrappers = self.modules["comfy.patcher_extension"].WrappersMP
        with (patch.dict(sys.modules, self.modules),
              patch.object(wrappers, "DIFFUSION_MODEL", memory.KIND, create=True)):
            policy, _ = memory.setup(self.model, self.device)
            self.assertIsNotNone(policy)
            self.assertEqual(self.model.get_wrappers(memory.KIND, memory.KEY), [policy])
            self.model.dynamic = False
            other, _ = memory.setup(self.model, self.device)
            self.assertIsNone(other)
        memory.clear(self.model)
        self.assertFalse(self.model.get_wrappers(memory.KIND, memory.KEY))


class IntegrationTests(unittest.TestCase):
    def test_disabled_by_default_and_explicit_enable(self):
        model = Model()
        with (patch.dict(sys.modules, fake_modules), patch.object(g.runtime, '_device', return_value=torch.device('cuda:0')),
              patch.object(g.runtime, '_info', return_value='mock'), patch.object(g.compute, '_configure_compute', return_value=(None, 'a', 'c', 'f')),
              patch.object(gemm, 'setup', return_value=(None, 'gemm=test')) as gs,
              patch.object(memory, 'setup', return_value=(None, 'memory=test')) as ms):
            _, status = g.GPUOptimizer().patch(model)
            gs.assert_not_called()
            ms.assert_called_once()
            self.assertIn('gemm=off; memory=test', status)
            _, status = g.GPUOptimizer().patch(model, mode='Optimize', gemm_optimization=True, memory_scheduling=False)
            gs.assert_called_once()
            self.assertIn('gemm=test; memory=native', status)
            g.GPUOptimizer().patch(model, gemm_optimization=False, memory_scheduling=False)
            gs.assert_called_once()
            ms.assert_called_once()
            g.GPUOptimizer().patch(model, mode='Monitor')
            gs.assert_called_once()
            ms.assert_called_once()

    def test_sage_profile_category(self):
        self.assertEqual(profile.category('_Z25qk_int_sv_f16_attn_kernel'), 'attention')


if __name__ == '__main__':
    unittest.main()
