# MiniMax H3 memory regression tests and GPU benchmark

## CPU regression tests

From the `comfyui-solricks` repository root, using the existing ComfyUI Python environment:

```powershell
& "D:\ComfyUI_windows_portable\python_embeded\python.exe" -m unittest discover -s tests -p "test_h3*.py" -v
```

These tests require PyTorch, NumPy, Pillow and OpenCV, but no GPU, model files or running ComfyUI server. The synthetic VAE and sampler validate geometry, deterministic noise indexing, overlap normalization, frame order, recovery and exception cleanup. They do not establish visual equivalence for a real diffusion model.

## GPU benchmark

Run in a separate process, preferably after stopping the ComfyUI server to avoid competing GPU allocations. The benchmark loads the installed H3 diffusion model, video VAE, latent upscaler and refiner LoRA. It uses the node's fixed defaults, optionally text conditioning, and compares actual output frames across budgets. External custom nodes and audio conditioning are not loaded in this benchmark; a workflow using those patches or audio can produce different results.

Use the same model files, prompt, source video, target resolution and ComfyUI/PyTorch versions for comparisons. For example, from the repository root in PowerShell, replace the model, VAE, LoRA and source video filenames with the installed ones:

```powershell
$python = "D:\ComfyUI_windows_portable\python_embeded\python.exe"
& $python tests/benchmark_h3.py `
  --comfy-dir "D:\ComfyUI_windows_portable\ComfyUI" `
  --video "D:\Videos\source.mp4" `
  --model "YOUR_H3_FL2VA_MODEL.safetensors" `
  --vae "YOUR_H3_VIDEO_VAE.safetensors" `
  --lora "h3_upscale_refiner_bf16.safetensors" `
  --megapixels 2.0 --frames 120 `
  --budgets 49152 32768 16384 8192 4096 0 `
  --comfy-arg=--normalvram --skip-lpips `
  --output h3_benchmark_3090.json
```

`0` selects the adaptive budget. The first successful trial is the comparison reference, not a ground-truth video. For GB10 or other larger GPUs, a 65536-token reference trial can be added. If an OOM retry lowers a requested budget, the JSON records both the requested and effective values. Choose a long enough clip to exercise temporal and spatial partitioning. `--frames 0` processes the whole clip. Use `--repeats 2` or more to evaluate run-to-run variance. The default latent upscaler filename is `minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors`; override it with `--upscale-model` if needed. The standard `extra_model_paths.yaml` is read automatically; `--extra-model-paths` accepts additional configuration files. Optional `--text-encoder` and `--prompt` enable native H3 text conditioning. `--no-source-detail` allows a separate experiment on raw H3 output; source-detail protection is on by default.

LPIPS is an optional benchmark dependency, not a runtime dependency of the node. To enable it, install `lpips` in the same environment (with compatible existing torch, torchvision, scipy and tqdm), then remove `--skip-lpips`. For example:

```powershell
& $python -m pip install --no-deps lpips
```

This avoids changing the installed CUDA PyTorch packages. LPIPS uses AlexNet on CPU and may need to download pretrained weights on its first run. By default the longest side is capped at 512 pixels to limit metric cost; `--lpips-max-side 0` requests full resolution. The chosen resolution is recorded in the report. OpenCV is used for video input and SSIM.

## Report interpretation

- `seconds`, `frames_per_second`: synchronized node wall time including encode, upscale, refinement, decode, recovery and CPU output handling. Initial model file loading, video reading and metric calculation are excluded. The ComfyUI cache is unloaded before each trial, but OS/disk caches can remain warm.
- `peak_allocated_bytes`, `peak_reserved_bytes`: CUDA allocator peaks on the selected device. These do not include all driver, custom-kernel or unified-memory allocations. `device_free_before_bytes` and `device_free_after_bytes` are snapshots, not a device-wide peak.
- `rgb_psnr_db`: global RGB PSNR against the reference output, using nominal range [0,1]. An exact match has `identical: true` and a JSON null PSNR (mathematically infinite).
- `rgb_ssim`: mean per-frame RGB SSIM (11x11 Gaussian, sigma 1.5, valid region, data range 1).
- `lpips_alex`: mean per-frame AlexNet LPIPS; null if disabled.
- `temporal_delta_mae`: mean absolute error between consecutive-frame RGB differences of candidate and reference. This measures agreement with reference motion/temporal changes, not absolute flicker or quality.
- `attempted_budgets`, `effective_budget`, `decode_retry_windows`, `events`: actual runtime choices and fallbacks. Compare trials using the actual plans, not only the requested budgets.

The full source IMAGE batch and the reference/current output batches occupy system RAM. Use a short clip first. A lower budget can change receptive context and output quality even with identical model precision, seed and sigmas. A real GPU test is required to quantify that effect.

## Memory policy

The initial auto budget retains the old capacity-based ceiling under low memory pressure and is reduced according to ComfyUI's available memory and estimated offloadable weights under pressure. The estimate excludes target-model weights, dynamic model mappings and detected unified-memory devices (including GB10); these are not treated as independently reclaimable VRAM. It is a heuristic, not a guaranteed fit. No new UI control or model dependency is required. Explicit benchmark budgets bypass the initial heuristic, but OOM recovery remains active. Decode starts with the existing 30-token geometry and, when temporal chunking is enabled, retries smaller aligned windows only after a recognized allocation failure. It retains the existing neighbouring-token context. System RAM exhaustion or an OOM at the smallest window can still fail.
