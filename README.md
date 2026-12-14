# SOLRICKS — ComfyUI Video & Optimization Tools
<p align="center">
  <img src="https://img.shields.io/badge/ComfyUI--Manager-Verified-green?style=flat-square&logo=github" alt="ComfyUI Manager Verified">
  <img src="https://img.shields.io/badge/release-Optimization%20Pack%200.2.4-orange?style=flat-square&logo=github" alt="Optimization Pack 0.2.4">
  <img src="https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square&logo=python" alt="Python 3.10+">
  <a href="https://github.com/SOLRICKS/comfyui-solricks/stargazers">
    <img src="https://img.shields.io/github/stars/SOLRICKS/comfyui-solricks?style=flat-square&logo=github&color=24292f&label=stars" alt="GitHub stars">
  </a>
</p>

A collection of ComfyUI nodes for AI video production, post-processing, and performance optimization.

## Installation

Search for **SOLRICKS** in ComfyUI Manager, or clone this repository into `ComfyUI/custom_nodes/`. For a manual install, install the dependencies in `requirements.txt` using ComfyUI’s Python environment. Restart ComfyUI after installation or updates.

---

## GPU Optimizer

`Load Diffusion Model → LoRA → GPU Optimizer → Sampler`

GPU inference optimization with automatic model detection, architecture-specific kernel fusion, adaptive kernel dispatch, attention optimization, GEMM autotuning, and memory scheduling.

- **Multi-Model Fusion** — Architecture-specific Triton kernels for supported MiniMax H3, WAN 2.1/2.2, LTX-Video, HunyuanVideo, NVIDIA Cosmos Predict2, FLUX, Krea 2, Z-Image, Qwen-Image, Ideogram 4.0, Stable Diffusion 3/3.5, SDXL, and SD 1.5 architectures.
- **Adaptive Kernel Dispatch** — Runtime kernel selection based on workload characteristics and measured performance, including H3 segment-aware dispatch and row-tiled kernels.
- **Adaptive Residual Reuse** — Sampler-local reuse of transformer computations for supported MiniMax H3 and Lumina architectures.
- **Adaptive Attention** — Evaluates compatible attention backends while preserving existing attention overrides.
- **Adaptive GEMM** — Experimental, opt-in shape-specific kernel autotuning for supported FP32, FP16, BF16, INT8, INT4, FP8, MXFP8, and NVFP4 computation paths, including Blackwell-specific acceleration, with numerical validation and native fallback.
- **Persistent Autotuning** — Reuses measured GEMM, adaptive dense attention, and H3 kernel dispatch plans across sessions, reducing repeated benchmarking overhead through automatic compatibility checks, numerical validation, and native fallback.
- **Adaptive Memory Scheduler** — Adjusts native prefetch behavior according to available memory and runtime pressure.
- **Adaptive Sparse Attention** — Experimental, opt-in reduction of attention computation with numerical validation and native fallback.
- **Dynamic VRAM** — Retains ComfyUI's native memory management and offloading.
- **Runtime Monitoring & Profiling** — Reports sampling performance, GPU telemetry, and optional kernel-level execution statistics.
- **Automatic Model Detection** — Displays the detected model architecture directly on the node.
- **Native Fallback** — Retains native computation when an optimization is unavailable, incompatible, or fails validation.

Supports NVIDIA CUDA GPUs, with limited functionality on AMD ROCm. Optimization availability and performance depend on GPU architecture, model compatibility, numerical validation, and runtime conditions.

**Performance:** Up to 32.6% lower sampling wall time observed in MiniMax H3 warm-run testing.

### Modes

| Mode | Description |
| :--- | :--- |
| **Fast (default)** | Enables adaptive computational reuse on supported architectures. May change generation results. |
| **Optimize** | Enables supported optimizations without approximate residual reuse. Recommended for quality-sensitive workflows. |
| **Monitor** | Provides runtime diagnostics and GPU telemetry without enabling GPU Optimizer compute optimizations. |

**Nightly:** GPU Optimizer v0.6.0 introduces expanded multi-model fusion, Adaptive GEMM, persistent autotuning, adaptive kernel dispatch, residual reuse, memory scheduling, experimental sparse attention, and runtime profiling. These features are available through the latest source code. Stable release users remain on v0.5.0.

**Attention quality:** Use **Preserve** (default) to retain the existing attention backend or **Adaptive dense** for automatic numerical validation and performance probing. Explicit attention modes bypass numerical probes. Quantized attention and experimental approximate computation may change generation results.

---

## GB10-Attn

![NVIDIA GB10](https://img.shields.io/badge/NVIDIA_GB10-SM121-76B900)
![Status](https://img.shields.io/badge/Status-Beta-blue)

`Load Diffusion Model → GB10-Attn → LoRA / Sampler`

Use ComfyUI’s native Sol-Attn backend on compatible NVIDIA GB10 systems. Start with **Balanced** and `strict` disabled. Check `status` to confirm activation. Unsupported setups pass the original model through when `strict` is disabled.

Use one attention replacement per model. GB10 performance and visual quality benchmarks are pending.

---

## MiniMax H3 Upscaler

Upscale an H3 video in latent space, then refine it with an H3 LoRA. Connect `model`, `vae`, and `images`. Set `fps` to the source frame rate. The node returns `images` and `audio`.

<table>
  <thead>
    <tr><th>Before — 1376×768</th><th>After — MiniMax H3 Upscaler · 1952×1088</th></tr>
  </thead>
  <tbody>
    <tr>
      <td width="50%"><video controls playsinline preload="metadata" width="100%" src="https://github.com/user-attachments/assets/5177d194-77af-4bbd-99d4-5f116a9997e7"></video></td>
      <td width="50%"><video controls playsinline preload="metadata" width="100%" src="https://github.com/user-attachments/assets/2f3b9e7f-cfec-4792-b04e-f4725c955e39"></video></td>
    </tr>
    <tr>
      <td align="center"><a href="https://huggingface.co/SOLRICKS/MiniMax-H3-Upscaler/resolve/main/Minimax_H3_I2V.mp4">Open original video</a></td>
      <td align="center"><a href="https://huggingface.co/SOLRICKS/MiniMax-H3-Upscaler/resolve/main/Minimax_H3_I2V_Upscaler.mp4">Open upscaled video</a></td>
    </tr>
  </tbody>
</table>

*Both clips contain 243 frames at 24 FPS. The links open the full-quality MP4 files.*

[Example workflow](workflows/MiniMax_H3_Upscaler.json) · [Hugging Face models and workflows](https://huggingface.co/SOLRICKS/MiniMax-H3-Upscaler) · [Visual AI Models & Tools](https://huggingface.co/collections/SOLRICKS/visual-ai-models-and-tools)

<details>
<summary>Model downloads, setup, and memory settings</summary>

Use a current ComfyUI build with H3 latent upscaling support. The example workflow uses [VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) for MP4 export.

| Model | Download | Place in |
|---|---|---|
| INT8 refiner LoRA | [h3_upscale_refiner_int8.safetensors](https://huggingface.co/SOLRICKS/MiniMax-H3-Upscaler/resolve/main/h3_upscale_refiner_int8.safetensors?download=true) | `ComfyUI/models/loras/` |
| FP16 latent upscaler | [minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors](https://huggingface.co/SOLRICKS/MiniMax-H3-Upscaler/resolve/main/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors?download=true) | `ComfyUI/models/latent_upscale_models/` |

Place a compatible H3 FL2VA diffusion model in `models/diffusion_models/` and the H3 video VAE in `models/vae/`. Select the installed filenames in the workflow. Start with the base model so the upscaler can apply its own refiner LoRA. [Example H3 models](https://huggingface.co/Kijai/MiniMax-H3-experimental)

Choose a target at least as large as the input. Use **temporal chunking** for long clips and **spatial tiling** for large frames. Both reduce peak VRAM use. The source and output batches still need system RAM.

Connect `audio` to pass through the soundtrack. Add `audio_vae` for soundtrack conditioning during refinement.

</details>

---

## Video Anti-Aliasing (TAA + DLAA)

Reduce flicker, shimmer, and jagged edges at the original resolution. Start with **Auto**. Choose **Performance** for previews, **Balanced** for general cleanup, or **High Detail** for hair and fine edges.

<p align="center">
  <strong>TAA + DLAA Comparison — Before / After</strong>
</p>

https://github.com/user-attachments/assets/9772e56f-6c9f-4dc0-a8c9-03701fb25102

<details>
<summary>Included models, controls, and video chunks</summary>

The pack includes `DLAANet.safetensors` for edge cleanup and `DLAATexture.safetensors` for optional texture refinement. Keep both files in `nodes/taa_dlaa/`.

| Control | Effect |
|---|---|
| `dlaa_intensity` | Sets the overall strength. Set it to 0 to bypass processing. |
| `texture_intensity` | Adjusts the optional texture pass. Set it to 0 to disable it. |
| `motion_stability` | Increase it to reduce shimmer in moving areas. |

For consecutive batches, use **Video Chunks**. Connect `state` to the next batch’s `previous_state` and keep the same settings and resolution. Leave `previous_state` empty for the first batch of each clip.

</details>

> The anti-aliasing nodes use independent PyTorch implementations of temporal and spatial anti-aliasing. They operate without NVIDIA’s proprietary DLAA or DLSS SDKs.

---

## TrueHDR

GPU Accelerated Video HDR10 Enhancement Engine.

Adaptive contrast, detail enhancement, temporal stabilization and hybrid memory management.

Supports SDR and HDR10 export (BT.2020, ST.2084 PQ, HEVC Main 10, MaxCLL and MaxFALL).

https://github.com/user-attachments/assets/5852ae0f-64df-43cb-82b7-2277df85f563

*SDR preview of TrueHDR enhancement.*

---

## Shot Repair

`VAE Decode → Shot Repair → Video Combine`

Detect and repair facial identity drift in AI-generated videos. Compatible with T2V and I2V workflows across video models.

- **Auto Repair** (default) repairs confirmed 1–4 frame defects using optical flow.
- **Scan** reports facial identity inconsistencies and passes through the original frames.

Existing workflows that use the original five-mode node can still load it as **Shot Repair (Legacy V3)**.

YuNet and SFace models are automatically downloaded and verified on first use. Subsequent runs work offline.

---

## Safety Checker

`Text / Prompt → Safety Checker → CLIP Text Encode`

Checks prompts against rules in 15 languages and stops restricted prompts before generation. It runs on the CPU and covers prompt text only.

---

## License

SOLRICKS node code is licensed under the [MIT License](LICENSE). Separately downloaded model weights keep their own licenses. The H3 refiner follows the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/6818f6c32d12b210915e44ad56a4228c2608f160/LICENSE).
