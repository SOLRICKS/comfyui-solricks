import copy
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'nodes'))
import GPUOptimizer as g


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
        self.fusion = g._H3Fusion(native, None, self.device)
        self.fusion._launch = Mock(side_effect=reference_kernel)
        self.h = torch.randn(64, 512, dtype=torch.bfloat16)
        self.s = torch.randn(4, 512, dtype=torch.float32)
        self.c = torch.randn(4, 512, dtype=torch.float32)
        self.ctx = patch.object(g, '_capturing', return_value=False)
        self.ctx.start()
        self.addCleanup(self.ctx.stop)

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
        self.fusion._launch.side_effect = lambda h,*args: h.zero_()
        x = self.h.clone()
        expected = native(x.clone(), self.s, self.c, [(0, 64, 0)])
        self.assertTrue(torch.equal(self.fusion(x, self.s, self.c, [(0,64,0)]), expected))
        self.assertEqual(self.fusion.calls, 0)
        self.assertEqual(self.fusion._launch.call_count, 1)

    @torch.no_grad()
    def test_probe_oom_keeps_original(self):
        self.fusion._launch.side_effect = torch.cuda.OutOfMemoryError('out of memory')
        expected = native(self.h.clone(), self.s, self.c, [(0,64,0)])
        self.assertTrue(torch.equal(self.fusion(self.h.clone(), self.s, self.c, [(0,64,0)]), expected))
        self.assertEqual(self.fusion.calls, 0)

    @torch.no_grad()
    def test_fatal_error_not_replayed(self):
        self.fusion._launch.side_effect = RuntimeError('illegal memory access')
        with self.assertRaisesRegex(RuntimeError,'illegal memory access'):
            self.fusion(self.h.clone(), self.s, self.c, [(0,64,0)])

    @torch.no_grad()
    def test_inplace_error_not_replayed(self):
        self.fusion(self.h.clone(), self.s, self.c, [(0,64,0)])
        self.fusion._launch.side_effect = RuntimeError('no available kernel')
        with self.assertRaisesRegex(RuntimeError,'no available kernel'):
            self.fusion(self.h.clone(), self.s, self.c, [(0,64,0)])
        self.assertEqual(self.fusion.calls, 1)

    @torch.no_grad()
    def test_layout_and_small_segment_fallback(self):
        x = self.h.clone()
        segs = [(0, 8, 1), (8, 64, 2)]
        self.assertTrue(torch.equal(self.fusion(x, self.s, self.c, segs),native(self.h.clone(),self.s,self.c,segs)))
        self.assertEqual(self.fusion.snapshot(),(1,56*512,1))
        x = torch.randn(512,64,dtype=torch.float16).T
        expected = native(x.clone(),self.s,self.c,[(0,64,1)])
        self.assertTrue(torch.equal(self.fusion(x,self.s,self.c,[(0,64,1)]),expected))
        self.assertEqual(self.fusion.calls,1)

    @torch.no_grad()
    def test_index_validation_and_version(self):
        row=torch.zeros(64,dtype=torch.long)
        self.assertTrue(self.fusion._valid_rows(row,64,4))
        row[0]=4
        self.assertFalse(self.fusion._valid_rows(row,64,4))
        with self.assertRaises(IndexError):
            self.fusion(self.h.clone(),self.s,self.c,[(0,64,row)])
        self.assertEqual(self.fusion._launch.call_count,0)

    @torch.inference_mode()
    def test_inference_row_map(self):
        row=torch.arange(64)%4
        expected=native(self.h.clone(),self.s,self.c,[(0,64,row)])
        self.assertTrue(torch.equal(self.fusion(self.h.clone(),self.s,self.c,[(0,64,row)]),expected))
        self.assertEqual(self.fusion.calls,1)

    @torch.no_grad()
    def test_capture_preserves_native(self):
        with patch.object(g,'_capturing',return_value=True):
            self.fusion(self.h.clone(),self.s,self.c,[(0,64,0)])
        self.fusion._launch.assert_not_called()

    def test_grad_enabled_uses_native(self):
        self.fusion(self.h.clone(),self.s,self.c,[(0,64,0)])
        self.fusion._launch.assert_not_called()


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        core=types.ModuleType('comfy.ldm.minimax.model')
        core.__dict__.update(torch=torch, _mod_scale_shift=native)
        exec('''class DiTBlock(torch.nn.Module):
    def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
        h = _mod_scale_shift(x, t_emb[0], t_emb[1], mod_segments)
        return attention(h) if attention else h
class MiniMaxH3Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([DiTBlock(), DiTBlock()])
''',core.__dict__)
        self.core=core
        self.root=core.MiniMaxH3Model()
        class Patcher:
            def __init__(self,root):
                self.root=root; self.object_patches={};self.model_options={'transformer_options':{g._OVERRIDE: object()}};self.wrappers={}
            def get_model_object(self,name):
                if name in self.object_patches:return self.object_patches[name]
                obj=self.root
                for item in name.split('.')[1:]:obj=getattr(obj,item)
                return obj
            def add_object_patch(self,name,value):self.object_patches[name]=value
            def remove_wrappers_with_key(self,*args):pass
            def get_wrappers(self,*args):return []
        self.model=Patcher(self.root)
        modules={}
        for name in ('comfy','comfy.ldm','comfy.ldm.minimax'):
            mod=types.ModuleType(name);mod.__path__=[];modules[name]=mod
        modules['comfy.ldm.minimax'].model=core
        modules[core.__name__]=core
        self.ctx=patch.dict(sys.modules,modules);self.ctx.start();self.addCleanup(self.ctx.stop)
        self.ctx2=patch.object(g,'_installed',return_value=True);self.ctx2.start();self.addCleanup(self.ctx2.stop)
        self.ctx3=patch.object(g,'_load_modulation_kernel',return_value=object());self.ctx3.start();self.addCleanup(self.ctx3.stop)

    @torch.no_grad()
    def test_model_scoped_forward_keeps_attention(self):
        fusion,status=g._fusion_setup(self.model,torch.device('cpu'))
        self.assertIn('2 blocks',status)
        fusion._launch=Mock(side_effect=reference_kernel)
        x=torch.randn(64,512,dtype=torch.float16)
        shift,scale=torch.randn(4,512),torch.randn(4,512)
        segments=[(0,64,1)];attn=Mock(side_effect=lambda h:h+1)
        fn=self.model.object_patches['diffusion_model.blocks.0.forward']
        opts=self.model.model_options['transformer_options']
        with patch.object(g,'_capturing',return_value=False):
            out=fn(x.clone(),(shift,scale),segments,None,transformer_options=opts,attention=attn)
            ref=native(x.clone(),shift,scale,segments)+1
            self.assertTrue(torch.equal(out,ref));self.assertEqual(fusion.calls,1)
            self.assertTrue(torch.equal(fn(x.clone(),(shift,scale),segments,None,{},attn),ref))
            self.assertEqual(fusion.calls,1)
        self.assertEqual(attn.call_count,2)
        self.assertIs(self.root.blocks[0].forward.__func__,self.core.DiTBlock.forward)

    def test_external_patch_preserved_and_off(self):
        key='diffusion_model.blocks.1.forward';external=object();self.model.object_patches[key]=external
        override=self.model.model_options['transformer_options'][g._OVERRIDE]
        _,status=g._fusion_setup(self.model,torch.device('cpu'))
        self.assertIn('1 blocks',status)
        g._clear_owned(self.model,'sample','apply')
        self.assertEqual(self.model.object_patches,{key:external})
        self.assertNotIn(g._FUSION_MARK,self.model.model_options['transformer_options'])
        self.assertIs(self.model.model_options['transformer_options'][g._OVERRIDE],override)

    def test_changed_forward_signature_retains_native(self):
        def changed(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None, extra=None):
            return x

        with patch.object(self.core.DiTBlock, 'forward', changed):
            fusion, status = g._fusion_setup(self.model, torch.device('cpu'))
        self.assertIsNone(fusion)
        self.assertIn('H3 forward changed', status)
        self.assertFalse(self.model.object_patches)

    def test_replaced_modulation_retains_native(self):
        def changed(h, shift, scale, segments):
            return h

        with patch.object(self.core, '_mod_scale_shift', changed):
            fusion, status = g._fusion_setup(self.model, torch.device('cpu'))
        self.assertIsNone(fusion)
        self.assertIn('H3 forward changed', status)
        self.assertFalse(self.model.object_patches)

    def test_unsupported_model_not_patched(self):
        self.model.root=torch.nn.Linear(2,2)
        fusion,status=g._fusion_setup(self.model,torch.device('cpu'))
        self.assertIsNone(fusion);self.assertFalse(self.model.object_patches)


@unittest.skipUnless(torch.cuda.is_available() and not g._is_hip() and g._installed('triton'), 'NVIDIA CUDA and Triton required')
class RealTritonTests(unittest.TestCase):
    @torch.inference_mode()
    def check_dtype(self,dtype):
        device=torch.device('cuda',torch.cuda.current_device())
        kernel=g._load_modulation_kernel()
        fusion=g._H3Fusion(native,kernel,device)
        rng=torch.Generator(device=device).manual_seed(7)
        h=torch.randn((103,3072),device=device,dtype=dtype,generator=rng)
        table=torch.randn((12,3072*6),device=device,dtype=torch.float32,generator=rng)
        shift,scale=table.chunk(6,dim=1)[:2]
        for row in (3,torch.arange(103,device=device)%12):
            x=h.clone();ref=native(h.clone(),shift,scale,[(0,len(h),row)])
            actual=fusion(x,shift,scale,[(0,len(h),row)])
            torch.cuda.synchronize(device)
            self.assertTrue(torch.equal(actual,ref))
        self.assertEqual(fusion.calls,2,'Triton did not pass the exact probe')

    def test_fp16(self):self.check_dtype(torch.float16)
    def test_bf16(self):
        if not torch.cuda.is_bf16_supported():self.skipTest('BF16 unavailable')
        self.check_dtype(torch.bfloat16)


if __name__ == '__main__':
    unittest.main()
