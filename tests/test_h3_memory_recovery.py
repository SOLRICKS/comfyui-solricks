# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
"""CPU regression tests: H3 memory policy, cleanup and temporal geometry."""
import sys
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nodes"))
import MiniMaxH3Upscaler as h3

GIB = 1024 ** 3


def fake_runtime():
    return SimpleNamespace(progress=Mock(), check_cancel=Mock(), release=Mock(),
                           notice=Mock(), begin_refinement=Mock())


def clip(tokens=65):
    return torch.arange(tokens, dtype=torch.float32).view(1, 1, tokens, 1, 1).expand(1, 24, tokens, 1, 1).contiguous()


class FakeVAE:
    """Pointwise synthetic decoder with the same 1/4/4/4/4 frame clock."""
    def __init__(self, limit=None, fail_at=None):
        self.limit, self.fail_at = limit, fail_at
        self.calls = []
        self.failed_tensor = None

    def decode(self, value):
        start = int(value[0, 0, 0, 0, 0])
        size = value.shape[2]
        self.calls.append((start, size))
        if self.limit is not None and size > self.limit and (self.fail_at is None or start >= self.fail_at):
            temporary = torch.ones(8)
            self.failed_tensor = weakref.ref(temporary)
            raise torch.cuda.OutOfMemoryError("synthetic allocation")
        repeats = torch.tensor([1 if (start + i) % 5 == 0 else 4 for i in range(size)])
        values = torch.repeat_interleave(value[0, 0, :, 0, 0], repeats)
        return values[:, None, None, None].expand(-1, 16, 16, 3).clone()


class BudgetTests(unittest.TestCase):
    def test_idle_legacy_ceiling(self):
        for total, expected in ((24, 49152), (32, 65536), (72, 65536), (128, 65536)):
            self.assertEqual(h3._adaptive_token_budget(total * GIB, total * GIB), expected)

    def test_pressure_monotonic_and_bounded(self):
        values = [h3._adaptive_token_budget(24 * GIB, free * GIB) for free in range(25)]
        self.assertEqual(values, sorted(values))
        self.assertEqual(values[0], 4096)
        self.assertLess(values[5], values[20])
        self.assertLess(values[20], values[24])
        self.assertEqual(h3._adaptive_token_budget(24 * GIB, 24 * GIB, 100 * GIB), 49152)

    def test_offload_credit_and_reserve(self):
        self.assertGreater(h3._adaptive_token_budget(24 * GIB, 8 * GIB, 8 * GIB),
                           h3._adaptive_token_budget(24 * GIB, 8 * GIB))
        self.assertLess(h3._adaptive_token_budget(24 * GIB, 10 * GIB, reserve=4 * GIB),
                        h3._adaptive_token_budget(24 * GIB, 10 * GIB))
        self.assertEqual(h3._adaptive_token_budget(24 * GIB, 24 * GIB, reserve=24 * GIB), 4096)

    def test_reclaimable_models_only_once_and_not_target_or_dynamic(self):
        gpu, cpu = torch.device('cuda:0'), torch.device('cpu')
        def model(backing=None, dynamic=False, current=gpu, offload=cpu):
            return SimpleNamespace(model=object() if backing is None else backing, load_device=gpu,
                                   current_loaded_device=lambda: current, offload_device=offload,
                                   is_dynamic=lambda: dynamic, loaded_size=lambda: 3 * GIB)
        target, other = model(), model()
        management = SimpleNamespace(loaded_models=lambda: [target, model(target.model), other,
            model(other.model), model(dynamic=True), model(current=cpu), model(offload=gpu), None])
        self.assertEqual(h3._reclaimable_model_bytes(management, gpu, target, SimpleNamespace(name='Discrete GPU')), 3 * GIB)
        self.assertEqual(h3._reclaimable_model_bytes(management, gpu, target, SimpleNamespace(name='NVIDIA GB10')), 0)
        self.assertEqual(h3._reclaimable_model_bytes(management, gpu, target, SimpleNamespace(integrated=True)), 0)

    def test_runtime_budget_uses_comfy_free_memory_without_unloading(self):
        runtime = object.__new__(h3._Runtime)
        runtime.mm = SimpleNamespace(get_torch_device=lambda: torch.device('cuda:0'),
                                     get_free_memory=Mock(return_value=6 * GIB),
                                     unload_all_models=Mock(), minimum_inference_memory=lambda: GIB)
        with patch.object(torch.cuda, 'get_device_properties', return_value=SimpleNamespace(total_memory=24 * GIB)):
            self.assertEqual(runtime.budget(12345), 12345)
            runtime.mm.get_free_memory.assert_not_called()
            self.assertLess(runtime.budget(0), 49152)
            runtime.mm.get_free_memory.assert_called_once_with(torch.device('cuda:0'))
        runtime.mm.unload_all_models.assert_not_called()
        runtime.mm.get_torch_device = lambda: torch.device('cpu')
        self.assertEqual(runtime.budget(0), 16384)


class DecodeTests(unittest.TestCase):
    def test_default_geometry_and_trim(self):
        vae = FakeVAE()
        count = h3._frame_boundary(65) - 3
        result = h3._decode_frames(fake_runtime(), vae, clip(), count)
        self.assertEqual(vae.calls, [(0, 37), (25, 40), (55, 10)])
        expected = FakeVAE().decode(clip())[:count]
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_oom_reduces_window_and_preserves_frame_order(self):
        for limit in (29, 19, 17):
            with self.subTest(limit=limit):
                vae, runtime = FakeVAE(limit), fake_runtime()
                def recover(**kwargs):
                    self.assertTrue(kwargs['unload'])
                    self.assertIsNone(sys.exc_info()[0])
                    self.assertIsNone(vae.failed_tensor())
                runtime.release.side_effect = recover
                count = h3._frame_boundary(65) - 2
                result = h3._decode_frames(runtime, vae, clip(), count)
                torch.testing.assert_close(result, FakeVAE().decode(clip())[:count], rtol=0, atol=0)
                self.assertGreater(runtime.release.call_count, 0)
                self.assertTrue(all(start % 5 == 0 for start, _ in vae.calls))

    def test_retry_after_committed_window_does_not_repeat_frames(self):
        vae, runtime = FakeVAE(27, fail_at=25), fake_runtime()
        count = h3._frame_boundary(65)
        result = h3._decode_frames(runtime, vae, clip(), count)
        torch.testing.assert_close(result, FakeVAE().decode(clip()), rtol=0, atol=0)
        self.assertEqual(vae.calls.count((0, 37)), 1)

    def test_source_detail_applied_once_per_frame(self):
        count = h3._frame_boundary(35) - 1
        runtime, vae = fake_runtime(), FakeVAE(19)
        source = torch.arange(count, dtype=torch.float32).view(-1, 1, 1, 1).expand(-1, 2, 2, 3)
        seen = []
        with patch.object(h3, '_preserve_source_frame', side_effect=lambda dst, src: seen.append(int(src[0,0,0]))):
            h3._decode_frames(runtime, vae, clip(35), count, source)
        self.assertEqual(seen, list(range(count)))

    def test_terminal_oom_and_disabled_retry(self):
        for allow in (True, False):
            runtime = fake_runtime()
            with self.assertRaisesRegex(RuntimeError, 'VAE decode ran out of memory') as raised:
                h3._decode_frames(runtime, FakeVAE(1), clip(35), 119, allow_retry=allow)
            self.assertIsInstance(raised.exception.__cause__, torch.cuda.OutOfMemoryError)
            self.assertEqual(runtime.release.call_count, 3 if allow else 0)

    def test_non_oom_and_short_decode_propagate(self):
        runtime = fake_runtime()
        for vae in (SimpleNamespace(decode=Mock(side_effect=ValueError('bad input'))),
                    SimpleNamespace(decode=lambda x: torch.zeros(1, 16, 16, 3))):
            with self.assertRaises((ValueError, RuntimeError)):
                h3._decode_frames(runtime, vae, clip(), 100)
        runtime.release.assert_not_called()

    def test_cancellation_not_retried(self):
        class Interrupted(Exception): pass
        runtime = fake_runtime()
        with self.assertRaises(Interrupted):
            h3._decode_frames(runtime, SimpleNamespace(decode=Mock(side_effect=Interrupted())), clip(), 100)
        runtime.release.assert_not_called()


class UpscaleCleanupTests(unittest.TestCase):
    def test_latent_upscale_recovers_and_releases_failed_tensor_locals(self):
        refs, spans = [], []
        class Nested:
            def __init__(self, tensors):
                self.tensors = tensors
        def upscale(patcher, payload, width, height):
            part = payload["samples"].tensors[0]
            spans.append(part.shape[2])
            if part.shape[2] > 20:
                temporary = torch.zeros(1)
                refs.append(weakref.ref(temporary))
                raise torch.cuda.OutOfMemoryError("synthetic allocation")
            return ({"samples": Nested((part.expand(-1, -1, -1, 2, 2).clone(),))},)
        runtime = fake_runtime()
        runtime.loader = SimpleNamespace(execute=lambda name: (object(),))
        runtime.upscale_node = SimpleNamespace(execute=upscale)
        def check_release(**kwargs):
            if kwargs.get("unload"):
                self.assertIsNone(sys.exc_info()[0])
                self.assertTrue(all(ref() is None for ref in refs))
        runtime.release.side_effect = check_release
        with patch.dict(sys.modules, {"comfy.nested_tensor": SimpleNamespace(NestedTensor=Nested)}):
            output, _ = h3._Runtime.enlarge(runtime, clip(), "fake", (32, 32), True)
        torch.testing.assert_close(output, clip().expand(-1, -1, -1, 2, 2))
        self.assertEqual(spans[:2], [65, 30])
        self.assertTrue(all(span <= 15 for span in spans[2:]))


class ConsistencyTests(unittest.TestCase):
    def test_pointwise_refinement_across_temporal_and_spatial_budgets(self):
        # Fake pointwise sampler: validates overlap/noise/index arithmetic only,
        # not context-dependent diffusion-model quality. Non-square, >40 tokens.
        torch.manual_seed(1)
        source = torch.rand(1, 1, 45, 24, 32)
        audio = torch.zeros(1, 32, 2, 200)
        schedule = h3._refine_schedule(0.6, 2)
        runtime = fake_runtime()
        def sample(model, prompt, sampler, sigmas, video, soundtrack, noise, seed):
            return video * 0.9 + (noise * 0.01 if noise is not None else 0.0)
        runtime.sampler_call = sample
        refiner = h3._Refinement(runtime, None, [], None, schedule, audio, 42)
        with torch.inference_mode():
            outputs = [refiner.run(source, budget, True, True, 'stepped') for budget in (65536, 16384, 4096)]
        self.assertGreater(outputs[-1][2], outputs[0][2])
        self.assertGreater(outputs[-1][1], outputs[0][1])
        for result, _, _ in outputs[1:]:
            torch.testing.assert_close(result, outputs[0][0], rtol=2e-6, atol=5e-7)
            torch.testing.assert_close(result.diff(dim=2), outputs[0][0].diff(dim=2), rtol=2e-5, atol=7e-7)

    def test_cleanup_releases_chained_traceback_locals(self):
        refs = []
        def failed():
            x = torch.zeros(1)
            refs.append(weakref.ref(x))
            raise torch.cuda.OutOfMemoryError('inner')
        def outer():
            y = torch.zeros(1)
            refs.append(weakref.ref(y))
            try:
                failed()
            except Exception as error:
                raise RuntimeError('CUDA out of memory') from error
        try:
            outer()
        except RuntimeError as error:
            saved = error
            h3._discard_failed_frames(error)
        self.assertTrue(all(ref() is None for ref in refs))
        self.assertIsNotNone(saved.__cause__)


if __name__ == '__main__':
    unittest.main()
