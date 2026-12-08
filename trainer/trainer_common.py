# Shared DLAA and texture training code.


import argparse
import io
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image


try:
    from torchvision.models import vgg16, VGG16_Weights
    HAS_VGG = True
except Exception:
    HAS_VGG = False

from torch.amp import GradScaler, autocast


VALIDATION_PROTOCOL = 2
IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}


class DLAANet(nn.Module):
    def __init__(self, base_channels=192):
        super().__init__()

        self.register_buffer(
            "sobel_x",
            torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3),
        )
        self.register_buffer(
            "sobel_y",
            torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3),
        )
        self.register_buffer(
            # Stored in the model weights for use during inference (TAA jittering).
            # Not used during the training forward pass.
            "jitter_offsets",
            torch.tensor([
                [0.0000, -0.1667],
                [-0.2500, 0.1667],
                [0.2500, -0.3889],
                [-0.3750, -0.0556],
                [0.1250, 0.2778],
                [-0.1250, -0.2778],
                [0.3750, 0.0556],
                [-0.4375, 0.3889],
                [0.0625, -0.4630],
                [-0.3125, 0.1296],
                [0.1875, -0.2963],
                [-0.4375, -0.0370],
                [0.3125, 0.2407],
                [-0.0625, -0.2037],
                [0.4375, 0.0185],
                [-0.4688, 0.3148],
            ], dtype=torch.float32),
        )

        self.enc1 = nn.Sequential(
            nn.Conv2d(3, base_channels, 3, padding=1, bias=False),
            nn.GroupNorm(12, base_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1, bias=False),
            nn.GroupNorm(12, base_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1, dilation=1, bias=False),
            nn.GroupNorm(12, base_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, base_channels, 3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(12, base_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, base_channels, 3, padding=4, dilation=4, bias=False),
            nn.GroupNorm(12, base_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, base_channels, 3, padding=1, dilation=1, bias=False),
            nn.GroupNorm(12, base_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.dec = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1, bias=False),
            nn.GroupNorm(12, base_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.reconstructor = nn.Conv2d(64, 3, 3, padding=1, bias=False)
        self._init_weights()

    def _init_weights(self):
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="leaky_relu")
            elif isinstance(layer, nn.GroupNorm):
                nn.init.constant_(layer.weight, 1)
                nn.init.constant_(layer.bias, 0)
        nn.init.zeros_(self.reconstructor.weight)

    def forward(self, x):
        feat_low = self.enc1(x)
        feat_high = self.enc2(feat_low)
        context = self.bottleneck(feat_high)
        decoded = self.dec(torch.cat([context, feat_low], dim=1))
        residual = self.reconstructor(decoded)
        return torch.clamp(x + residual, 0.0, 1.0)


class TargetOnlyDataset(Dataset):
    def __init__(self, root, split="train", patch_size=192, augment=True, val_ratio=0.10, seed=42, mode="dlaa"):
        self.root = Path(root)
        self.split = split
        self.seed = seed
        self.mode = mode
        if mode not in ("dlaa", "texture") or split not in ("train", "val") or not 0 < val_ratio < 1 or patch_size < 16:
            raise ValueError("Invalid split, validation ratio or patch size")
        self.patch_size = patch_size
        self.augment = augment and split == "train"

        if not self.root.exists():
            raise FileNotFoundError(f"Dataset folder not found: {self.root}")

        files = sorted([p for p in self.root.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])
        if not files:
            raise RuntimeError(f"No images found in: {self.root}")

        rng = random.Random(seed)
        rng.shuffle(files)

        if len(files) < 2:
            raise ValueError("At least two images are required for separate train/validation sets")
        val_count = min(len(files) - 1, max(1, int(len(files) * val_ratio)))
        val_files = files[:val_count]
        train_files = files[val_count:] if val_count > 0 else files

        self.files = val_files if split == "val" else train_files

        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.files)

    def _load_rgb(self, path):
        with Image.open(path) as img:
            return img.convert("RGB")

    def _resize_if_needed(self, img):
        w, h = img.size
        ps = self.patch_size
        if w < ps or h < ps:
            scale = max(ps / max(w, 1), ps / max(h, 1))
            nw = max(ps, int(w * scale + 0.5))
            nh = max(ps, int(h * scale + 0.5))
            img = img.resize((nw, nh), Image.BICUBIC)
        return img

    def _random_crop(self, img):
        img = self._resize_if_needed(img)
        w, h = img.size
        ps = self.patch_size
        x = random.randint(0, w - ps)
        y = random.randint(0, h - ps)
        return img.crop((x, y, x + ps, y + ps))

    def _center_crop(self, img):
        img = self._resize_if_needed(img)
        w, h = img.size
        ps = self.patch_size
        x = max(0, (w - ps) // 2)
        y = max(0, (h - ps) // 2)
        return img.crop((x, y, x + ps, y + ps))

    def __getitem__(self, idx):
        path = self.files[idx]
        target = self._load_rgb(path)

        if self.split == "train":
            target = self._random_crop(target)
        else:
            target = self._center_crop(target)

        if self.augment:
            if random.random() < 0.5:
                target = target.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                target = target.transpose(Image.FLIP_TOP_BOTTOM)
            if random.random() < 0.25:
                target = target.rotate(random.choice([90, 180, 270]), expand=True)
                target = self._random_crop(target)

        target_t = self.to_tensor(target)
        rng = random if self.split == "train" else random.Random(self.seed + idx)
        generator = None if self.split == "train" else torch.Generator().manual_seed(self.seed + idx)
        degrade = degrade_input if self.mode == "dlaa" else degrade_texture
        input_a = degrade(target_t.unsqueeze(0), strong=True, rng=rng, generator=generator).squeeze(0)
        input_b = degrade(target_t.unsqueeze(0), strong=False, rng=rng, generator=generator).squeeze(0)

        return input_a, input_b, target_t, path.name


def _jpeg_roundtrip_tensor(x, quality):
    to_pil = transforms.ToPILImage()
    to_tensor = transforms.ToTensor()
    out = []
    for img in x:
        pil = to_pil(img.detach().cpu().clamp(0, 1))
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        out.append(to_tensor(Image.open(buf).convert("RGB")))
    return torch.stack(out, dim=0).to(x.device)


def _resize_phase(x, size, mode, offset_x=0.0, offset_y=0.0):
    if offset_x == 0.0 and offset_y == 0.0:
        if mode == "nearest":
            return F.interpolate(x, size=size, mode="nearest-exact")
        return F.interpolate(x, size=size, mode=mode, align_corners=False)

    batch, channels = x.shape[:2]
    theta = torch.eye(2, 3, device=x.device, dtype=x.dtype).expand(batch, -1, -1).clone()
    theta[:, 0, 2] = offset_x
    theta[:, 1, 2] = offset_y
    grid = F.affine_grid(theta, (batch, channels, *size), align_corners=False)
    return F.grid_sample(x, grid, mode=mode, padding_mode="border", align_corners=False)


def resample_with_phase(x, size, down_mode, up_mode, dx=0.0, dy=0.0):
    h, w = x.shape[-2:]
    # Offset the sampling lattice, then undo the phase on reconstruction.
    ox, oy = 2.0 * dx / w, 2.0 * dy / h
    low = _resize_phase(x, size, down_mode, ox, oy)
    return _resize_phase(low, (h, w), up_mode, -ox, -oy)


def degrade_input(x, strong=True, rng=None, generator=None):
    rng = random if rng is None else rng
    h, w = x.shape[-2:]

    if strong:
        scale = rng.choices(
            [0.50, 0.58, 0.625, 0.75, 0.875],
            weights=[0.22, 0.20, 0.22, 0.24, 0.12],
            k=1
        )[0]
    else:
        scale = rng.choices(
            [0.75, 0.875, 0.95],
            weights=[0.35, 0.40, 0.25],
            k=1
        )[0]

    nh = max(16, int(h * scale))
    nw = max(16, int(w * scale))

    if strong:
        down_mode = rng.choices(
            ["nearest", "bilinear", "bicubic"],
            weights=[0.45, 0.35, 0.20],
            k=1
        )[0]
        up_mode = rng.choices(
            ["nearest", "bilinear", "bicubic"],
            weights=[0.30, 0.35, 0.35],
            k=1
        )[0]
    else:
        down_mode = rng.choices(
            ["nearest", "bilinear", "bicubic"],
            weights=[0.20, 0.45, 0.35],
            k=1
        )[0]
        up_mode = rng.choices(
            ["nearest", "bilinear", "bicubic"],
            weights=[0.15, 0.45, 0.40],
            k=1
        )[0]

    shift_prob = 0.80 if strong else 0.60
    shift_amount = 0.70 if strong else 0.35
    dx = dy = 0.0
    if rng.random() < shift_prob:
        dx = rng.uniform(-shift_amount, shift_amount)
        dy = rng.uniform(-shift_amount, shift_amount)
    y = resample_with_phase(x, (nh, nw), down_mode, up_mode, dx, dy)

    checker_prob = 0.15 if strong else 0.06

    if rng.random() < checker_prob:
        checker = torch.ones_like(y)
        checker[:, :, ::2, 1::2] *= rng.uniform(0.80, 0.95)
        checker[:, :, 1::2, ::2] *= rng.uniform(0.80, 0.95)

        y = torch.clamp(y * checker, 0.0, 1.0)
        y = F.avg_pool2d(
            F.pad(y, (1, 1, 1, 1), mode="reflect"),
            kernel_size=3,
            stride=1
        )

    sharpen_prob = 0.32 if strong else 0.20
    sharpen_strength = (0.18, 0.40) if strong else (0.10, 0.22)

    if rng.random() < sharpen_prob:
        blur = F.avg_pool2d(
            F.pad(y, (1, 1, 1, 1), mode="reflect"),
            kernel_size=3,
            stride=1
        )
        detail = y - blur
        y = torch.clamp(y + detail * rng.uniform(*sharpen_strength), 0.0, 1.0)

    noise_prob = 0.10 if strong else 0.05
    noise_sigma = (0.0015, 0.0050) if strong else (0.0010, 0.0030)

    if rng.random() < noise_prob:
        noise = torch.randn(y.shape, dtype=y.dtype, device=y.device, generator=generator) * rng.uniform(*noise_sigma)
        y = torch.clamp(y + noise, 0.0, 1.0)

    quant_prob = 0.10 if strong else 0.06

    if rng.random() < quant_prob:
        levels = rng.choice([128, 160, 192, 224])
        y = torch.round(y * levels) / levels

    jpeg_prob = 0.10 if strong else 0.06
    jpeg_quality = (65, 88) if strong else (75, 92)

    if rng.random() < jpeg_prob:
        quality = rng.randint(*jpeg_quality)
        y = _jpeg_roundtrip_tensor(y, quality)

    return torch.clamp(y, 0.0, 1.0)


def degrade_texture(x, strong=True, rng=None, generator=None):
    rng = random if rng is None else rng
    h, w = x.shape[-2:]

    # Strong blur so the model learns to restore texture.
    if rng.random() < 0.8:
        sigma = rng.uniform(0.5, 2.0) if strong else rng.uniform(0.2, 1.0)
        x = transforms.functional.gaussian_blur(x, kernel_size=(5,5), sigma=sigma)

    # Resolution loss through downscale and upscale.
    scale = rng.uniform(0.4, 0.6) if strong else rng.uniform(0.7, 0.9)
    nh, nw = max(16, int(h * scale)), max(16, int(w * scale))

    # Pick a random downscale mode for varied texture loss.
    down_mode = rng.choice(["bilinear", "bicubic", "area"])
    y = F.interpolate(x, size=(nh, nw), mode=down_mode, align_corners=False if down_mode != "area" else None)

    # Upscale back to the original size, leaving a slightly blurred image.
    y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)

    # Light noise so the model sees texture under mild degradation.
    if rng.random() < 0.3:
        noise = torch.randn(y.shape, dtype=y.dtype, device=y.device, generator=generator) * rng.uniform(0.001, 0.005)
        y = torch.clamp(y + noise, 0.0, 1.0)

    return torch.clamp(y, 0.0, 1.0)


class PerceptualLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        if not HAS_VGG:
            self.vgg = None
            return
        try:
            vgg = vgg16(weights=VGG16_Weights.DEFAULT).features[:8].to(device).eval()
        except Exception:
            self.vgg = None
            return
        for p in vgg.parameters():
            p.requires_grad = False
        self.vgg = vgg
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def forward(self, pred, target):
        if self.vgg is None:
            return pred.new_tensor(0.0)
        pred_n = (pred - self.mean) / self.std
        tgt_n = (target - self.mean) / self.std
        return F.l1_loss(self.vgg(pred_n), self.vgg(tgt_n))


class LossPack(nn.Module):
    def __init__(self, device, use_perceptual=True):
        super().__init__()
        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sy = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        lap = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("sx", sx)
        self.register_buffer("sy", sy)
        self.register_buffer("lap", lap)
        self.perceptual = PerceptualLoss(device) if use_perceptual else None

    def luma(self, x):
        return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

    def edge_map(self, x):
        y = self.luma(x)
        ex = F.conv2d(y, self.sx, padding=1)
        ey = F.conv2d(y, self.sy, padding=1)
        return torch.sqrt(ex * ex + ey * ey + 1e-6)

    def lap_map(self, x):
        return F.conv2d(self.luma(x), self.lap, padding=1)

    def charbonnier(self, pred, target, eps=1e-3):
        diff = pred - target
        return torch.mean(torch.sqrt(diff * diff + eps * eps))

    def frequency_loss(self, pred, target):
        pred_fft = torch.fft.rfft2(pred.float(), norm="ortho")
        tgt_fft = torch.fft.rfft2(target.float(), norm="ortho")
        return F.l1_loss(torch.log1p(torch.abs(pred_fft)), torch.log1p(torch.abs(tgt_fft)))

    def smooth_loss(self, x):
        dx = torch.mean(torch.abs(x[:, :, :, :-1] - x[:, :, :, 1:]))
        dy = torch.mean(torch.abs(x[:, :, :-1, :] - x[:, :, 1:, :]))
        return dx + dy

    def forward(self, pred_a, pred_b, target, args):
        with autocast(device_type=pred_a.device.type, enabled=False):
            return self._forward_fp32(pred_a, pred_b, target, args)

    def _forward_fp32(self, pred_a, pred_b, target, args):
        pred_a, pred_b, target = pred_a.float(), pred_b.float(), target.float()
        edge_target = self.edge_map(target)
        lap_target = self.lap_map(target)
        l1 = (F.l1_loss(pred_a, target) + F.l1_loss(pred_b, target)) * 0.5
        edge = (F.l1_loss(self.edge_map(pred_a), edge_target) +
                F.l1_loss(self.edge_map(pred_b), edge_target)) * 0.5
        lap = (F.l1_loss(self.lap_map(pred_a), lap_target) +
               F.l1_loss(self.lap_map(pred_b), lap_target)) * 0.5
        freq = (self.frequency_loss(pred_a, target) + self.frequency_loss(pred_b, target)) * 0.5
        charb = (self.charbonnier(pred_a, target) + self.charbonnier(pred_b, target)) * 0.5
        smooth = (self.smooth_loss(pred_a) + self.smooth_loss(pred_b)) * 0.5
        temporal = F.l1_loss(pred_a, pred_b)
        perceptual = (self.perceptual(pred_a, target) + self.perceptual(pred_b, target)) * 0.5 if self.perceptual is not None else pred_a.new_tensor(0.0)

        total = (
            args.w_l1 * l1 +
            args.w_edge * edge +
            args.w_lap * lap +
            args.w_freq * freq +
            args.w_charb * charb +
            args.w_smooth * smooth +
            args.w_temporal * temporal +
            args.w_perceptual * perceptual
        )

        parts = {
            "total": float(total.detach().cpu()),
            "l1": float(l1.detach().cpu()),
            "edge": float(edge.detach().cpu()),
            "lap": float(lap.detach().cpu()),
            "freq": float(freq.detach().cpu()),
            "charb": float(charb.detach().cpu()),
            "smooth": float(smooth.detach().cpu()),
            "temporal": float(temporal.detach().cpu()),
            "perceptual": float(perceptual.detach().cpu()),
        }
        return total, parts


def cpu_state_dict(state_dict):
    return {k: v.detach().cpu().contiguous() for k, v in state_dict.items()}


def make_fp16_state_dict(state_dict):
    packed = {}
    for k, v in state_dict.items():
        if torch.is_floating_point(v):
            packed[k] = v.detach().cpu().half()
        else:
            packed[k] = v.detach().cpu()
    return packed


def restoration_metrics(pred, target):
    pred, target = pred.float(), target.float()
    mse = (pred - target).square().flatten(1).mean(1)
    psnr = -10.0 * torch.log10(mse.clamp_min(1e-12))
    coords = torch.arange(11, device=pred.device, dtype=pred.dtype) - 5
    kernel = torch.exp(-coords.square() / (2 * 1.5 ** 2))
    kernel /= kernel.sum()
    window = (kernel[:, None] * kernel[None, :]).expand(pred.shape[1], 1, 11, 11).contiguous()
    def avg(x):
        return F.conv2d(x, window, groups=pred.shape[1])
    a, b = avg(pred), avg(target)
    va = (avg(pred.square()) - a.square()).clamp_min(0)
    vb = (avg(target.square()) - b.square()).clamp_min(0)
    cov = avg(pred * target) - a * b
    ssim = ((2*a*b + 0.01**2) * (2*cov + 0.03**2) /
            ((a.square() + b.square() + 0.01**2) * (va + vb + 0.03**2)))
    return psnr, ssim.flatten(1).mean(1)


@torch.no_grad()
def validate(model, loader, loss_fn, device, args, max_batches=None, lpips_model=None):
    was_training = model.training
    model.eval()
    totals = {"loss": 0.0, "psnr_a": 0.0, "psnr_b": 0.0, "ssim_a": 0.0, "ssim_b": 0.0}
    if lpips_model is not None:
        totals.update(lpips_a=0.0, lpips_b=0.0)
    count = 0
    try:
        for bi, (inp_a, inp_b, tgt, _) in enumerate(loader):
            inp_a, inp_b, tgt = (x.to(device, non_blocking=True) for x in (inp_a, inp_b, tgt))
            pred_a, pred_b = model(inp_a), model(inp_b)
            loss, _ = loss_fn(pred_a, pred_b, tgt, args)
            n = tgt.shape[0]
            totals["loss"] += loss.item() * n
            for key, pred in (("a", pred_a), ("b", pred_b)):
                psnr, ssim = restoration_metrics(pred, tgt)
                totals[f"psnr_{key}"] += psnr.sum().item()
                totals[f"ssim_{key}"] += ssim.sum().item()
                if lpips_model is not None:
                    totals[f"lpips_{key}"] += lpips_model(pred.float()*2-1, tgt.float()*2-1).sum().item()
            count += n
            if max_batches is not None and bi + 1 >= max_batches:
                break
    finally:
        model.train(was_training)
    if not count:
        raise ValueError("Empty validation loader")
    result = {k: v / count for k, v in totals.items()}
    if not all(math.isfinite(v) for v in result.values()):
        raise RuntimeError("Non-finite validation metric")
    return result


@torch.no_grad()
def save_preview(model, loader, device, out_dir, step, max_items=4):
    was_training = model.training
    model.eval()
    try:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        inp_a, inp_b, tgt, _ = next(iter(loader))
        inp_a = inp_a[:max_items].to(device)
        inp_b = inp_b[:max_items].to(device)
        tgt = tgt[:max_items].to(device)
        pred_a, pred_b = model(inp_a), model(inp_b)
        grid = torch.cat([inp_a, inp_b, pred_a, pred_b, tgt], dim=0)
        save_image(grid, out_dir / f"preview_{step:06d}.png", nrow=inp_a.shape[0])
    finally:
        model.train(was_training)


def model_size_mb(path):
    return os.path.getsize(path) / (1024 * 1024)


def save_checkpoint(model, optimizer, scheduler, epoch, step, val_loss, out_dir, name, *, scaler=None, validation_config=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "step": step,
        "val_loss": val_loss,
        "validation_protocol": VALIDATION_PROTOCOL,
        "validation_config": validation_config,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
    }
    pth_path = out_dir / f"{name}.pth"
    torch.save(payload, pth_path)
    save_file(cpu_state_dict(model.state_dict()), str(out_dir / f"{name}.safetensors"))
    return model_size_mb(pth_path)


def save_best_snapshot(model, optimizer, scheduler, epoch, step, val_loss, out_dir, export_fp16=True, *, scaler=None, validation_config=None):
    archive_dir = Path(out_dir) / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    clean_val = f"{val_loss:.6f}".replace(".", "_")
    name = f"best_epoch_{epoch:03d}_val_{clean_val}"
    payload = {
        "epoch": epoch,
        "step": step,
        "val_loss": val_loss,
        "validation_protocol": VALIDATION_PROTOCOL,
        "validation_config": validation_config,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
    }
    torch.save(payload, archive_dir / f"{name}.pth")
    state = make_fp16_state_dict(model.state_dict()) if export_fp16 else cpu_state_dict(model.state_dict())
    save_file(state, str(archive_dir / f"{name}.safetensors"))
    return name


def save_inference_weights(model, out_dir, name="DLAANet", export_fp16=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    state = make_fp16_state_dict(model.state_dict()) if export_fp16 else cpu_state_dict(model.state_dict())

    pth_path = out_dir / f"{name}.pth"
    safe_path = out_dir / f"{name}.safetensors"

    torch.save(state, pth_path)
    save_file(state, str(safe_path))

    return model_size_mb(pth_path), model_size_mb(safe_path)


def train(args, mode="dlaa"):
    model_name = "DLAANet" if mode == "dlaa" else "DLAATexture"
    if args.batch_size < 1 or args.epochs < 1 or args.log_every < 1 or args.preview_every < 1 or (args.val_batches is not None and args.val_batches < 1):
        raise ValueError("Invalid training options")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    preview_dir = out_dir / "previews"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    train_set = TargetOnlyDataset(args.dataset, "train", args.patch_size, augment=True, val_ratio=args.val_ratio, seed=args.seed, mode=mode)
    val_set = TargetOnlyDataset(args.dataset, "val", args.patch_size, augment=False, val_ratio=args.val_ratio, seed=args.seed, mode=mode)
    validation_config = {
        "mode": mode, "seed": args.seed, "patch_size": args.patch_size,
        "val_ratio": args.val_ratio, "val_batches": args.val_batches,
        "batch_size": args.batch_size if args.val_batches is not None else None,
        "perceptual": not args.no_perceptual,
        "loss_weights": {k: v for k, v in vars(args).items() if k.startswith("w_")},
        "files": [f.name for f in val_set.files],
    }

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(0, args.workers // 2),
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = DLAANet(base_channels=args.base_channels).to(device)
    loss_fn = LossPack(device, use_perceptual=not args.no_perceptual).to(device)

    if not args.no_perceptual and loss_fn.perceptual.vgg is None:
        raise RuntimeError("VGG16 unavailable; install/cache weights or pass --no-perceptual")
    lpips_model = None
    if args.lpips:
        try:
            import lpips
        except ImportError as exc:
            raise RuntimeError("--lpips requires the optional lpips package") from exc
        lpips_model = lpips.LPIPS(net="alex").to(device).eval()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    best_val = math.inf
    step = 0
    start_epoch = 1
    log_data = []
    log_path = out_dir / "training_log.json"

    if args.resume is None and (log_path.exists() or (ckpt_dir / "last.pth").exists() or (ckpt_dir / "best.pth").exists()):
        raise ValueError("Output directory already contains training results; use --resume or a new --out-dir")

    if log_path.exists():
        try:
            log_data = json.loads(log_path.read_text(encoding="utf-8"))
        except Exception:
            log_data = []

    if args.resume is not None:
        resume_path = Path(args.resume)

        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

        checkpoint = torch.load(resume_path, map_location=device)

        model.load_state_dict(checkpoint["model"], strict=True)

        if "optimizer" in checkpoint and checkpoint["optimizer"] is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])

        if "scheduler" in checkpoint and checkpoint["scheduler"] is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])

        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        step = int(checkpoint.get("step", 0))
        if checkpoint.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(checkpoint["scaler"])

        best_path = ckpt_dir / "best.pth"
        same_validation = (checkpoint.get("validation_protocol") == VALIDATION_PROTOCOL and
                           checkpoint.get("validation_config") == validation_config)
        if not same_validation and (best_path.exists() or log_path.exists()):
            raise ValueError("Validation settings changed; use a new --out-dir when resuming")
        if best_path.exists():
            best_checkpoint = torch.load(best_path, map_location="cpu")
            if (best_checkpoint.get("validation_protocol") != VALIDATION_PROTOCOL or
                    best_checkpoint.get("validation_config") != validation_config):
                raise ValueError("Incompatible best checkpoint; use a new --out-dir")
            best_val = float(best_checkpoint["val_loss"])
        else:
            best_val = math.inf
            if not same_validation:
                print("Validation protocol/settings changed: resetting best validation score.")

        print("==============================================================")
        print(f"Resuming from : {resume_path}")
        print(f"Start epoch   : {start_epoch}")
        print(f"Step          : {step}")
        print(f"Best val      : {best_val:.6f}")
        print("==============================================================")

    print("==============================================================")
    print(f"{model_name} Trainer")
    print("==============================================================")
    print(f"Device      : {device}")
    print(f"Dataset     : {len(train_set)} train | {len(val_set)} val")
    print(f"Patch       : {args.patch_size}")
    print(f"Batch       : {args.batch_size}")
    print(f"Epochs      : {args.epochs}")
    print(f"Parameters  : {n_params / 1e6:.2f}M")
    print(f"Export      : {'FP16' if args.export_fp16 else 'FP32'}")
    print("==============================================================")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_samples = 0
        t0 = time.time()

        for inp_a, inp_b, tgt, _ in train_loader:
            inp_a = inp_a.to(device, non_blocking=True)
            inp_b = inp_b.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type="cuda", enabled=args.amp and device.type == "cuda"):
                pred_a = model(inp_a)
                pred_b = model(inp_b)
            loss, parts = loss_fn(pred_a, pred_b, tgt, args)

            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += float(loss.detach().cpu()) * tgt.shape[0]
            epoch_samples += tgt.shape[0]
            step += 1

            if step % args.log_every == 0:
                lr = optimizer.param_groups[0]["lr"]
                print(
                    f"[E{epoch:03d} S{step:06d}] loss={parts['total']:.6f} "
                    f"l1={parts['l1']:.5f} edge={parts['edge']:.5f} "
                    f"freq={parts['freq']:.5f} temp={parts['temporal']:.5f} lr={lr:.2e}"
                )

        scheduler.step()

        train_loss = epoch_loss / epoch_samples
        metrics = validate(model, val_loader, loss_fn, device, args, max_batches=args.val_batches, lpips_model=lpips_model)
        val_loss = metrics.pop("loss")

        if epoch % args.preview_every == 0 or epoch == 1:
            save_preview(model, val_loader, device, preview_dir, step)

        last_size = save_checkpoint(model, optimizer, scheduler, epoch, step, val_loss, ckpt_dir, "last", scaler=scaler, validation_config=validation_config)

        is_best = val_loss < best_val
        if is_best:
            best_val = val_loss
            save_checkpoint(model, optimizer, scheduler, epoch, step, val_loss, ckpt_dir, "best", scaler=scaler, validation_config=validation_config)
            snapshot_name = save_best_snapshot(model, optimizer, scheduler, epoch, step, val_loss, ckpt_dir, export_fp16=args.export_fp16, scaler=scaler, validation_config=validation_config)

            pth_size, safe_size = save_inference_weights(
                model,
                ckpt_dir,
                model_name,
                export_fp16=args.export_fp16
            )

            if pth_size > args.max_model_mb:
                print(f"[WARN] {model_name}.pth is {pth_size:.2f} MB, above limit {args.max_model_mb:.2f} MB")

            if safe_size > args.max_model_mb:
                print(f"[WARN] {model_name}.safetensors is {safe_size:.2f} MB, above limit {args.max_model_mb:.2f} MB")

            print(
                f"[BEST] val={best_val:.6f} | "
                f"{model_name}.pth={pth_size:.2f} MB | "
                f"{model_name}.safetensors={safe_size:.2f} MB | "
                f"archived={snapshot_name}"
            )

        elapsed = time.time() - t0
        row = {
            "epoch": epoch,
            "step": step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val": best_val,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": elapsed,
            "last_checkpoint_mb": last_size,
            "validation_protocol": VALIDATION_PROTOCOL,
            **metrics,
        }
        log_data.append(row)
        log_path.write_text(json.dumps(log_data, indent=2), encoding="utf-8")

        print("[VAL] " + " | ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        best_mark = " ★" if is_best else ""
        print(
            f"[E{epoch:03d}] train={train_loss:.6f} "
            f"val={val_loss:.6f} best={best_val:.6f} "
            f"time={elapsed:.1f}s{best_mark}"
        )

    print("Training complete.")
    print(f"Best validation loss: {best_val:.6f}")
    print(f"Output: {out_dir}")


def parse_args(mode="dlaa", argv=None):
    parser = argparse.ArgumentParser(description="DLAA Trainer" if mode == "dlaa" else "DLAATexture Trainer")
    parser.add_argument("--dataset", type=str, default="dataset")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=192)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--base-channels", type=int, default=192)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--preview-every", type=int, default=1)
    parser.add_argument("--val-batches", type=int, default=None)
    parser.add_argument("--max-model-mb", type=float, default=9.0)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-fp16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lpips", action="store_true")
    parser.add_argument("--no-perceptual", action="store_true")
    parser.add_argument("--out-dir", type=str, default="runs")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--resume", type=str, default=None)

    parser.add_argument("--w-l1", type=float, default=1.00)
    parser.add_argument("--w-edge", type=float, default=0.50)
    parser.add_argument("--w-lap", type=float, default=0.30)
    parser.add_argument("--w-freq", type=float, default=0.22 if mode == "dlaa" else 0.5)
    parser.add_argument("--w-charb", type=float, default=0.12)
    parser.add_argument("--w-smooth", type=float, default=0.01)
    parser.add_argument("--w-temporal", type=float, default=0.18 if mode == "dlaa" else 0.2)
    parser.add_argument("--w-perceptual", type=float, default=0.05 if mode == "dlaa" else 0.4)
    return parser.parse_args(argv)


