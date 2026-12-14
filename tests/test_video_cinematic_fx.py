"""Regression coverage for Video Cinematic FX output and cache lifetime."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import weakref

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nodes"))
import VideoCinematicFX as fx


def setUpModule():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    unittest.addModuleCleanup(torch.set_num_threads, previous_threads)


class CinematicFXTests(unittest.TestCase):
    def setUp(self):
        self.node = fx.VideoCinematicFX()
        for name in ("mm", "ProgressBar"):
            ctx = patch.object(fx, name, None)
            ctx.start()
            self.addCleanup(ctx.stop)
        ctx = patch.object(self.node, "_get_device", return_value=torch.device("cpu"))
        ctx.start()
        self.addCleanup(ctx.stop)
        self.images = torch.linspace(0, 1, 2 * 16 * 24 * 4).reshape(2, 16, 24, 4)

    def test_presets_preserve_shape_dtype_and_alpha(self):
        for preset in fx.CINEMATIC_PRESETS:
            with self.subTest(preset=preset):
                images = self.images.half()
                result, = self.node.execute(images, preset)
                self.assertEqual(result.shape, images.shape)
                self.assertEqual(result.dtype, images.dtype)
                self.assertEqual(result.device.type, "cpu")
                self.assertTrue(torch.isfinite(result).all())
                self.assertTrue(((result >= 0) & (result <= 1)).all())
                self.assertTrue(torch.equal(result[..., 3:], images[..., 3:]))

    def test_repeat_after_resolution_change_is_identical(self):
        expected, = self.node.execute(self.images, "Neon Night")
        self.node.execute(self.images[:, :13, :19], "Luxury Ad")
        actual, = self.node.execute(self.images, "Neon Night")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_cache_reused_within_run_and_cleared_after(self):
        caches, identities, refs = [], [], []
        original = self.node._process_frame

        def process(*args):
            cache = args[-1]
            result = original(*args)
            values = tuple(cache.vignette.values()) + tuple(cache.grid.values()) + tuple(cache.horizontal_kernel.values())
            self.assertEqual(len(values), 3)
            caches.append(cache)
            identities.append(tuple(id(value) for value in values))
            refs.extend(weakref.ref(value) for value in values)
            return result

        with patch.object(self.node, "_process_frame", side_effect=process):
            self.node.execute(self.images, "Neon Night")
        self.assertIs(caches[0], caches[1])
        self.assertEqual(identities[0], identities[1])
        self.assertFalse(caches[0].vignette or caches[0].grid or caches[0].horizontal_kernel)
        self.assertTrue(all(ref() is None for ref in refs))

    def test_cache_cleared_on_processing_error(self):
        original = self.node._process_frame
        caches = []

        def fail(*args):
            result = original(*args)
            caches.append(args[-1])
            self.assertTrue(caches[0].grid)
            raise RuntimeError("frame failure")

        with patch.object(self.node, "_process_frame", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "frame failure"):
                self.node.execute(self.images, "Neon Night")
        self.assertFalse(caches[0].vignette or caches[0].grid or caches[0].horizontal_kernel)

    def test_cache_cleared_on_interrupt(self):
        caches = []
        original = self.node._process_frame

        def process(*args):
            caches.append(args[-1])
            return original(*args)

        class InterruptManager:
            checks = 0

            def throw_exception_if_processing_interrupted(self):
                self.checks += 1
                if self.checks == 2:
                    raise KeyboardInterrupt("cancelled")

        with patch.object(fx, "mm", InterruptManager()), patch.object(
            self.node, "_process_frame", side_effect=process
        ):
            with self.assertRaises(KeyboardInterrupt):
                self.node.execute(self.images, "Neon Night")
        self.assertEqual(len(caches), 1)
        self.assertFalse(caches[0].vignette or caches[0].grid or caches[0].horizontal_kernel)

    def test_empty_batch_and_invalid_inputs(self):
        self.assertEqual(self.node.execute(self.images[:0], "Cinematic")[0].shape, self.images[:0].shape)
        with self.assertRaises(ValueError):
            self.node.execute(self.images[0], "Cinematic")
        with self.assertRaises(ValueError):
            self.node.execute(self.images[..., :2], "Cinematic")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device not available")
    def test_cuda_cache_released(self):
        caches, refs = [], []
        original = self.node._process_frame

        def process(*args):
            result = original(*args)
            cache = args[-1]
            caches.append(cache)
            tensors = tuple(cache.vignette.values()) + tuple(cache.grid.values()) + tuple(cache.horizontal_kernel.values())
            self.assertTrue(tensors and all(t.device.type == "cuda" for t in tensors))
            refs.extend(weakref.ref(t) for t in tensors)
            return result

        with patch.object(self.node, "_get_device", return_value=torch.device("cuda")), patch.object(
            self.node, "_process_frame", side_effect=process
        ):
            self.node.execute(self.images, "Neon Night")
        torch.cuda.synchronize()
        self.assertTrue(refs and all(ref() is None for ref in refs))
        self.assertFalse(caches[0].vignette or caches[0].grid or caches[0].horizontal_kernel)
