import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
NODE_DIR = ROOT / 'nodes' if (ROOT / 'nodes' / 'GPUOptimizer.py').is_file() else ROOT
sys.path.insert(0, str(NODE_DIR))
import GPUOptimizer as g


@unittest.skipUnless(torch.cuda.is_available() and not g.runtime._is_hip(), 'NVIDIA CUDA required')
class CUDASmokeTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device('cuda', torch.cuda.current_device())
        self.dtype = torch.float16
        generator = torch.Generator(device=self.device).manual_seed(7)
        self.q, self.k, self.v = [torch.randn(1, 128, 128, generator=generator,
                                             device=self.device, dtype=self.dtype)
                                 for _ in range(3)]

    def core(self):
        for parent in ROOT.parents:
            if (parent / 'comfy' / 'patcher_extension.py').is_file():
                if str(parent) not in sys.path:
                    sys.path.insert(0, str(parent))
                break
        try:
            from comfy.ldm.modules import attention
        except ImportError as error:
            self.skipTest(f'ComfyUI attention API unavailable: {error}')
        if not callable(getattr(attention, 'get_attention_function', None)):
            self.skipTest('ComfyUI attention registry unavailable')
        return attention

    @torch.no_grad()
    def test_cuda_events(self):
        result, elapsed = g.compute._timed(lambda: self.q + self.k, self.device)
        self.assertEqual(result.shape, self.q.shape)
        self.assertGreaterEqual(elapsed, 0)
        self.assertTrue(g.compute._equivalent(result, result.clone()))

    @torch.no_grad()
    def test_native_sdpa(self):
        core = self.core()
        sdpa = core.get_attention_function('pytorch', None)
        self.assertTrue(callable(sdpa))
        original = sdpa(self.q, self.k, self.v, 2)
        attention = g.compute._Attention(core, 'Adaptive dense', self.device, {'pytorch': sdpa})
        result = attention(sdpa, self.q, self.k, self.v, 2)
        torch.cuda.synchronize(self.device)
        self.assertTrue(g.compute._equivalent(original, result))
        self.assertTrue(torch.isfinite(result).all().item())

    @torch.no_grad()
    def test_adaptive_native_attention(self):
        core = self.core()
        sdpa = core.get_attention_function('pytorch', None)
        flash = core.get_attention_function('flash', None)
        if not callable(sdpa) or not callable(flash) or torch.cuda.get_device_capability(self.device) < (8, 0):
            self.skipTest('Registered FlashAttention not supported')
        attention = g.compute._Attention(core, 'Adaptive dense', self.device, {'flash': flash, 'pytorch': sdpa})
        reference = sdpa(self.q, self.k, self.v, 2)
        first = attention(sdpa, self.q, self.k, self.v, 2)
        second = attention(sdpa, self.q, self.k, self.v, 2)
        torch.cuda.synchronize(self.device)
        self.assertTrue(g.compute._equivalent(reference, first))
        self.assertTrue(g.compute._equivalent(reference, second))
        # A rejected candidate is a valid result; acceleration is not asserted.


if __name__ == '__main__':
    unittest.main()
