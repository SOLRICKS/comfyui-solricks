# DLAA Model Training Guide

You can use these tools to train new DLAA models from scratch or continue training from existing checkpoints.

Both trainers use a shared training framework (`trainer_common.py`) while maintaining separate degradation pipelines and loss weights.

### Recommended Hardware

- CUDA-compatible NVIDIA GPU
- At least 24 GB of VRAM recommended
- PyTorch 2.3 or later

## 1. Prepare the Dataset

Place your training images in the `dataset` folder.

Recommended dataset size:
5,000–10,000 HD images.

Run `Clean_Dataset.bat` to filter the images.

The cleaner checks for weak, broken, low-detail, document-like, or duplicate images. Rejected images are moved to the `_rejected` folder instead of being deleted.

## 2. Run a Smoke Test

Run the smoke test before starting a full training run.

Regression tests are also provided to verify loss calculations, deterministic validation, frequency-domain operations, and training compatibility.

If everything works correctly, continue with the actual training.

## 3. Train the Models

Run `Trainer_DLAA.bat` to train the main DLAA model.

Run `Trainer_Texture.bat` to train the optional texture refinement model.

Both trainers support:

- Mixed-precision training (AMP)
- FP32 loss and frequency-domain calculations
- Dual-input target supervision
- Temporal consistency loss
- Deterministic validation samples
- Automatic checkpoint saving
- PSNR and SSIM metrics
- Optional LPIPS evaluation

Additional command-line options:

- `--no-amp`: Disable mixed-precision training.
- `--no-export-fp16`: Export model weights in FP32.
- `--lpips`: Enable LPIPS evaluation (requires the optional LPIPS package).
- `--no-perceptual`: Disable VGG16