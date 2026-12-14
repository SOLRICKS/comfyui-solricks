import random
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import DataLoader

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trainer"))

import trainer_common as c
import Trainer_DLAA as dlaa
import Trainer_Texture as texture


class TrainerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_cli(self):
        for entry in (dlaa, texture):
            args = entry.parse_args(['--no-amp', '--no-export-fp16'])
            self.assertFalse(args.amp)
            self.assertFalse(args.export_fp16)
        self.assertEqual(dlaa.parse_args([]).w_freq, .22)
        self.assertEqual(texture.parse_args([]).w_perceptual, .4)

    def test_b_supervised(self):
        args = dlaa.parse_args(['--no-perceptual'])
        for k in vars(args):
            if k.startswith('w_'):
                setattr(args, k, 0.)
        args.w_l1 = 1.
        loss_fn = c.LossPack('cpu', False)
        target = torch.zeros(1, 3, 16, 16)
        a = target.clone().requires_grad_()
        b = torch.ones_like(a, requires_grad=True)
        loss, _ = loss_fn(a, b, target, args)
        self.assertAlmostEqual(loss.item(), .5)
        loss.backward()
        self.assertGreater(b.grad.abs().sum().item(), 0)

    def test_fft_half(self):
        loss_fn = c.LossPack('cpu', False)
        x = torch.rand(1, 3, 192, 192).half().requires_grad_()
        loss = loss_fn.frequency_loss(x, torch.zeros_like(x))
        self.assertEqual(loss.dtype, torch.float32)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_phase_alignment(self):
        ramp = torch.arange(64, dtype=torch.float32).view(1,1,1,64).expand(1,3,64,64)/63
        y = c.resample_with_phase(ramp, (32,32), 'bilinear', 'bilinear', .7, -.35)
        self.assertTrue(torch.allclose(y[..., 4:-4, 4:-4], ramp[..., 4:-4, 4:-4], atol=2e-6))

    def test_validation_and_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            root.mkdir()
            for i in range(5):
                x = torch.randint(0, 256, (32, 32, 3), dtype=torch.uint8)
                Image.fromarray(x.numpy()).save(root / f'{i}.png')
            for mode, entry, name in [('dlaa', dlaa, 'DLAANet'), ('texture', texture, 'DLAATexture')]:
                val = c.TargetOnlyDataset(root, 'val', 24, mode=mode, val_ratio=.4)
                train = c.TargetOnlyDataset(root, 'train', 24, mode=mode, val_ratio=.4)
                self.assertFalse(set(val.files) & set(train.files))
                a = val[0]
                expected = val.to_tensor(val._center_crop(val._load_rgb(val.files[0])))
                self.assertTrue(torch.equal(a[2], expected))
                random.seed(123)
                torch.manual_seed(999)
                b = val[0]
                self.assertTrue(all(torch.equal(x,y) for x,y in zip(a[:3], b[:3])))
                batches0 = list(DataLoader(val, batch_size=1, num_workers=0))
                batches2 = list(DataLoader(val, batch_size=1, num_workers=2))
                for x,y in zip(batches0,batches2):
                    self.assertTrue(all(torch.equal(u,v) for u,v in zip(x[:3],y[:3])))
                dest = Path(tmp)/mode
                args = entry.parse_args(['--dataset', str(root), '--out-dir', str(dest), '--epochs', '1', '--base-channels', '12', '--patch-size', '24', '--batch-size', '2', '--workers', '0', '--cpu', '--no-amp', '--no-perceptual', '--no-export-fp16'])
                entry.train(args)
                state = load_file(str(dest/'checkpoints'/f'{name}.safetensors'))
                c.DLAANet(12).load_state_dict(state, strict=True)
                self.assertEqual(state['enc1.0.weight'].dtype, torch.float32)
                self.assertIn('psnr_b', (dest/'training_log.json').read_text())
                checkpoint = torch.load(dest/'checkpoints'/'last.pth', map_location='cpu')
                self.assertEqual(checkpoint['validation_protocol'], c.VALIDATION_PROTOCOL)
                self.assertEqual(checkpoint['validation_config']['mode'], mode)
                c.save_inference_weights(c.DLAANet(12), dest, name='half_test', export_fp16=True)
                self.assertEqual(load_file(str(dest/'half_test.safetensors'))['enc1.0.weight'].dtype, torch.float16)


    def test_metrics_identity(self):
        x = torch.rand(2, 3, 16, 16)
        psnr, ssim = c.restoration_metrics(x,x)
        self.assertTrue(torch.allclose(psnr, torch.full_like(psnr,120)))
        self.assertTrue(torch.allclose(ssim, torch.ones_like(ssim)))

if __name__ == '__main__':
    unittest.main()
