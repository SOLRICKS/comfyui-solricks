# DLAA Model Training Guide

You can use these tools to train new DLAA models from scratch or continue training from existing checkpoints.

Both trainers use a shared training framework (`trainer_common.py`) while maintaining separate degradation pipelines and loss weights.

### Recommended Hardware and Software

- CUDA-compatible NVIDIA GPU
- At least 24 GB of VRAM recommended
- PyTorch 2.3 or later with compatible torchvision
- Python environment with Pillow and safetensors installed

The BAT files use `python` by default. Edit `PYTHON_EXECUTABLE` if you use a different Python environment. Run `Clean_Dataset.bat` from the `trainer` folder. VGG16 weights must be available (downloaded or cached) unless perceptual loss is disabled.

## 1. Prepare the Dataset

Place your training images in the `dataset` folder.

Recommended dataset size:
5,000–10,000 HD images.

Run `Clean_Dataset.bat` to filter the images.

The cleaner checks for weak, broken, low-detail, document-like, or duplicate images. Rejected images are moved to the `_rejected` folder instead of being deleted.

## 2. Run a Smoke Test

Run `Smoke_Test.bat` before starting a full training run.

The smoke test runs the DLAA trainer for two epochs using a separate output directory (`runs/smoke`, then `runs/smoke_2`, etc. for subsequent runs). It uses the configured dataset, so a large dataset can make this test lengthy.

Regression tests are also provided to verify loss calculations, deterministic validation, frequency-domain operations, and training compatibility. Run from the repository root:

```bash
python -m unittest discover -s tests -p "test_trainers.py" -v
```

If everything works correctly, continue with the actual training.

## 3. Train the Models

Run `Trainer_DLAA.bat` to train the main DLAA model.

Run `Trainer_Texture.bat` to train the optional texture refinement model.

The default output directories are `runs/dlaa` and `runs/texture`, relative to the `trainer` folder. The default training parameters remain 120 epochs, batch size 8, patch size 192, learning rate `1e-4`, and 4 workers. Edit the BAT settings for your hardware. If you run out of VRAM, reduce the batch size.

Set `USE_AMP=false` in a training BAT file to disable AMP.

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
- `--no-perceptual`: Disable VGG16 perceptual loss.

## 4. Checkpoints and Validation

Training loss, validation loss, PSNR, and SSIM are recorded in `training_log.json`. LPIPS is included when enabled. The metrics are reported separately for both degradation inputs.

The latest checkpoint is saved as `checkpoints/last.pth`. Best checkpoints and inference weights are saved when validation loss improves. Best snapshots are also stored in `checkpoints/archive`.

Run `Resume_Training.bat` to resume DLAA training from the latest checkpoint. Set `MODEL=texture` in the BAT file to resume Texture training. The default checkpoint and output paths follow the selected model.

Keep the original dataset, validation settings, loss weights, and model architecture when resuming the same run. `EPOCHS` is the total target epoch count, not the number of additional epochs. The optimizer and scheduler state are restored from the checkpoint.

For a new training run, choose an unused output directory if the default directory already contains training results. The trainer will not overwrite an existing run without `--resume`.

When resuming a checkpoint from an older trainer, use a fresh output directory and set `RESUME_PATH` to the old `.pth` checkpoint. Older validation scores are not directly comparable with the updated loss and validation protocol.

Only resume from trusted training checkpoints. Inference `.safetensors` files do not contain the optimizer and scheduler state required by `--resume`.

## 5. Output Files

**DLAANet.safetensors**

Main anti-aliasing refinement model for cleaner edges.

**DLAATexture.safetensors**

Optional texture refinement model for fine detail and micro-texture.

Model weights are exported in FP16 by default. FP32 export is also supported through `--no-export-fp16`.

Default output locations:

```text
runs/
├── dlaa/
│   ├── checkpoints/
│   │   ├── DLAANet.safetensors
│   │   ├── last.pth
│   │   └── best.pth
│   ├── previews/
│   └── training_log.json
├── texture/
│   ├── checkpoints/
│   │   ├── DLAATexture.safetensors
│   │   ├── last.pth
│   │   └── best.pth
│   ├── previews/
│   └── training_log.json
└── smoke/
```

Both models maintain compatibility with the SOLRICKS DLAA inference architecture when trained with the default 192 base channels.
