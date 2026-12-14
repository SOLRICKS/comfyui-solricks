# SOLRICKS — Tests & Benchmarks

Run commands from the `comfyui-solricks` repository root using the existing ComfyUI Python environment. For Windows Portable, set:

```powershell
$python = "..\..\..\python_embeded\python.exe"
```

For a standard installation with its Python environment activated, use `$python = "python"` instead.

## Continuous integration

[Regression Tests](https://github.com/SOLRICKS/comfyui-solricks/actions/workflows/regression.yml) runs the Python CPU suites and JavaScript frontend tests on pushes and pull requests targeting `main`, or by manual dispatch. The workflow uses Ubuntu 24.04, Python 3.12, CPU PyTorch and FFmpeg with libx265. Hardware-specific CUDA, Triton and NVENC tests may be skipped when unavailable; a passing CI run does not establish GPU performance or end-to-end visual quality.

## Windows test launchers

Run these scripts from the repository root or the `tests` directory. They use the active virtual environment or Conda environment, a ComfyUI Portable Python installation, a local virtual environment, or Python on PATH. Pass the Python executable as the first argument to override detection. The environment must already have the required dependencies installed.

| Script | Suite |
| --- | --- |
| `run_gpu_optimizer_tests.bat` | GPU Optimizer Python regression tests |
| `run_h3_tests.bat` | MiniMax H3 regression tests |
| `run_taadlaa_tests.bat` | Video TAA + DLAA regression tests |
| `run_trainer_tests.bat` | Trainer regression tests |
| `run_truehdr_tests.bat` | TrueHDR, HDR10 and HDR metadata regression tests |
| `run_video_text_tests.bat` | Video Text Tracking regression tests |
| `run_video_fx_tests.bat` | Video Cinematic FX and Video Detail Refiner regression tests |
| `run_smoke_test.bat` | General smoke test |
| `run_all_tests.bat` | All Python suites and smoke test, followed by JavaScript tests when Node.js is available |

```powershell
.\tests\run_all_tests.bat
.\tests\run_gpu_optimizer_tests.bat "C:\path\to\python.exe"
```

Launchers return a nonzero exit code on failure. The all-tests launcher runs the suites in separate Python processes, stops at the first failure, and reports a skip for the JavaScript suite if Node.js is not installed. Use a terminal to keep the output visible.

## Regression tests

```powershell
# MiniMax H3 Upscaler
& $python -m unittest discover -s tests/minimax_h3 -t . -p "test_h3*.py" -v

# GPU Optimizer
& $python -m unittest discover -s tests/gpu_optimizer -t . -p "test_gpu_optimizer_*.py" -v

# Video TAA + DLAA
& $python -m unittest discover -s tests/taa_dlaa -t . -p "test_video_taadlaa.py" -v

# Trainers
& $python -m unittest discover -s tests -t . -p "test_trainers.py" -v

# TrueHDR
& $python -m unittest discover -s tests/truehdr -t . -p "test_*.py" -v

# Video Text Tracking
& $python -m pytest tests/test_video_text.py -q

# Video Cinematic FX and Video Detail Refiner
& $python -m unittest discover -s tests -t . -p "test_video_[cd]*.py" -v
```

The `-t .` option keeps test packages separate from production modules during discovery. On Linux and macOS, activate the ComfyUI environment and run the same Python commands without the PowerShell `& $python` prefix (use `python` instead).

Video Text Tracking uses pytest, OpenCV, NumPy and PyTorch. Install pytest in the selected Python environment if it is not already available. The moving-label tests run deliberately on CPU and check six generated frames in RGB and RGBA for locked artwork, selective restoration and validation; they do not replace real-video or CUDA regression tests.

The optional frontend tests require Node.js with its built-in test runner:

```bash
node --test tests/gpu_optimizer/test_gpu_optimizer_ui.mjs
```

- **MiniMax H3 Upscaler:** geometry, deterministic noise, overlap normalization, memory recovery and attention compatibility.
- **GPU Optimizer:** model patch ownership, attention selection, preview handling, H3 modulation, compiler fallback and NVML power recovery. Hardware tests require compatible CUDA/Triton kernels and may be skipped when unavailable.
- **Video TAA + DLAA:** temporal processing, model loading and Video Chunks behavior.
- **Video Cinematic FX and Video Detail Refiner:** RGB/RGBA output, per-run cache lifetime, safe weight loading, model residency and OOM recovery. CPU tests use temporary checkpoints and mocked ComfyUI model management; optional CUDA tests check cache release and standalone model offloading.
- **Video Text Tracking:** projection and visibility limits, locked artwork and selective print restoration, occlusion masks, reference isolation, RGB/RGBA frame edits and moving-label regression.

- **TrueHDR:** enhancement profiles, highlight and chroma protection, temporal stabilization, adaptive memory management, SDR/PQ conversion, HDR10 encoding and metadata, and audio preservation.

TrueHDR tests require PyTorch and NumPy. FFmpeg and ffprobe with libx265 enable the HDR10 encoding and metadata integration tests; CUDA and NVENC checks require compatible NVIDIA hardware and software. Unsupported hardware or encoders may be skipped.

The CPU tests use synthetic inputs or mocked runtime components. They do not establish end-to-end visual equivalence on real diffusion models. H3 CPU tests require PyTorch, NumPy, Pillow and OpenCV; TAA + DLAA tests also use safetensors.

## Smoke test

```powershell
& $python tests/smoke_test.py
```

Windows users can also run `tests/run_smoke_test.bat`.

## MiniMax H3 GPU benchmark

Stop the ComfyUI server before benchmarking to avoid competing GPU allocations. Replace the paths and model filenames with those in your installation.

```powershell
& $python tests/minimax_h3/benchmark_h3.py `
  --comfy-dir "path/to/ComfyUI" `
  --video "path/to/source.mp4" `
  --model "YOUR_H3_FL2VA_MODEL.safetensors" `
  --vae "YOUR_H3_VIDEO_VAE.safetensors" `
  --lora "h3_upscale_refiner_bf16.safetensors" `
  --megapixels 2.0 --frames 120 `
  --budgets 49152 32768 16384 8192 4096 0 `
  --comfy-arg=--normalvram --skip-lpips `
  --output h3_benchmark.json
```

`0` selects the adaptive budget. The first successful trial is the comparison reference, not ground truth. Use `--repeats 2` or more to measure run-to-run variance. Larger GPUs can include a 65536-token reference trial. Start with a short clip; `--frames 0` processes the entire video.

The default latent upscaler is `minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors`. Use `--upscale-model` to override it, `--text-encoder` and `--prompt` for text conditioning, or `--extra-model-paths` for additional model directories. External custom-node patches and audio conditioning are not loaded by this benchmark.

The adaptive budget accounts for memory pressure and estimated reclaimable weights. Explicit budgets bypass the initial heuristic, but OOM recovery remains active. Smaller effective budgets can change receptive context and output quality. Unified-memory devices, dynamic mappings and target-model weights are not counted as independently reclaimable VRAM.

LPIPS is optional. If compatible dependencies are already installed, enable it by installing `lpips` and removing `--skip-lpips`:

```powershell
& $python -m pip install --no-deps lpips
```

LPIPS uses AlexNet on CPU and may download weights on the first run. Its default maximum image side is 512 pixels; `--lpips-max-side 0` uses full resolution.

## Video TAA + DLAA benchmark

```powershell
& $python tests/taa_dlaa/benchmark_taadlaa.py --device auto --frames 8 --repeats 3 --output taadlaa_benchmark.json
```

The benchmark compares the node presets against bypass using synthetic sequences. Add `--video "path/to/source.mp4"` for a local clip (requires FFmpeg and ffprobe), or `--baseline-node-dir` to compare against an older package. Use `--device cuda` to require CUDA.

## GPU Optimizer validation

The fusion microbenchmark is available at `tests/gpu_optimizer/benchmark_gpu_optimizer_fusion.py`.

For end-to-end performance measurements, compare the same workflow with GPU Optimizer bypassed and enabled. Keep the model, LoRAs, seed, sigmas, steps, resolution, attention backend and preview settings consistent. Leave `power_headroom_percent` at `0` unless testing power behavior specifically. Separate cold-start runs from warm runs and repeat measurements. Confirm that H3 Fusion is active in the runtime log when testing it.

## Reading benchmark results

| Metric | Meaning |
| --- | --- |
| `seconds`, `frames_per_second` | H3 synchronized node wall time and throughput; excludes initial model loading, video reading and metric calculation. |
| `peak_allocated_bytes`, `peak_reserved_bytes` | PyTorch CUDA allocator peaks, not total device or unified-memory usage. |
| `rgb_psnr_db`, `rgb_ssim` | Similarity to the reference output. Exact matches have `identical: true` and null PSNR. |
| `lpips_alex` | Optional perceptual distance from the reference. |
| `temporal_delta_mae` | Difference in consecutive-frame changes relative to the reference, not absolute flicker. |
| `effective_budget`, `attempted_budgets`, `decode_retry_windows`, `events` | Actual memory plans, retries and fallbacks. |

Use the same inputs, model files and software versions for comparisons. OS caches may remain warm between trials. Benchmark agreement with a reference does not prove absolute visual quality or compatibility with every workflow.
