# Qwedit Architecture & Design

**Qwedit** is a zero-Python C++20/CUDA image generation & editing inference engine and native Qt6 desktop studio engineered to run inside a strict **≤ 6 GiB VRAM** budget on Turing (`sm_75`) and newer NVIDIA CUDA GPUs.

## Core Hardware Constraints & Design Rules

1. **Zero PCIe traffic during denoising (PCIe-bandwidth aware):**
   - Keeps the Diffusion Transformer (DiT) and VAE **100% GPU-resident** during denoising so even bandwidth-constrained PCIe slots achieve full GPU compute throughput.
   - Large text/VL encoders run once per prompt (prefill only) via **double-buffered layer streaming** from pinned host RAM through a reusable ~250 MiB VRAM slot inside the shared scratch arena — never evicting the DiT.
2. **Turing (`sm_75+`) Compute Strategy:**
   - Designed to run efficiently starting from Turing (`sm_75`, which lacks native BF16/FP8/FP4 Tensor Cores) using FP16 Tensor Core GEMM (`cuBLASLt` HGEMM with FP32 accumulate), scaling cleanly onto Ampere (`sm_80`/`sm_86`) and Ada (`sm_89`) GPUs.
   - Weights are stored quantized on GPU (`INT4_G64` = 4.25 bpw or `INT6_G64` = 6.25 bpw) and dequantized per matrix into a reusable FP16 scratch buffer (~96 MiB) before calling `cuBLASLt` FP16 Tensor Core GEMM (`< 4%` dequant bandwidth overhead).
   - Attention uses tiled FP16 online-softmax FlashAttention ($O(N)$ memory) so `1024×1024` (`N = 4096`) avoids gigabyte $O(N^2)$ attention matrices.
3. **Strict VRAM Ceiling, Multi-GPU Selection & Instant `0 B` Unload:**
   - Every GPU allocation routes through explicit device selection (`--device <N>`, `GET /v1/devices`, `POST /v1/device`, or the desktop GPU picker, with `CUDA_DEVICE_ORDER=PCI_BUS_ID`) and tracks allocated bytes against a configurable budget (default `5.75 GiB`).
   - `POST /v1/unload` (and optional idle auto-unload) releases all CUDA buffers immediately so other workloads can reclaim GPU memory whenever needed.

## Model Plugin Contract (`qwedit::ImageEngine`)

All model families implement `qwedit::ImageEngine` (`include/qwedit/engine.h`):

| Model Backend | Status | DiT Footprint | Encoder Strategy | Capabilities |
| :--- | :--- | :--- | :--- | :--- |
| **`moss`** (`MOSS-Image-SFT` + 4-step / 3-step LoRA) | **Primary** | `5.08B` (`2.52 GiB` Q4 / `3.70 GiB` Q6) | Streamed `Qwen3.5-9B` (3:1 GDN:Attn, text-only, `~3.45 GiB` pinned RAM) | Fast 4-step / 3-step T2I, dense bilingual text, native JSON spatial layout, optional base 50-step CFG + SLG |
| **`qwen21`** (`Qwen-Image-2.1-Turbo`) | **Planned** | `7.11B` (`3.55 GiB` Q4) | Streamed `Qwen3-VL-8B` (36 layers + ViT) | Unified 8-step T2I + multi-image editing (up to 10 refs) + native RGBA VAE |

Both backends share:
- `src/core/` (`Device`, `QPack` mmap/pinned reader, `PNG/JPEG` I/O)
- `src/text/` (Qwen2/3.5 BPE tokenizer + chat templates)
- `src/kernels/common/` (`INT4_G64` / `INT6_G64` dequant + `cuBLASLt` FP16/FP32 GEMM)
- `src/kernels/attn/` (Tiled `sm_75` FlashAttention — bidirectional, causal, GQA, RoPE)
- `src/kernels/dit/` (RMSNorm, AdaLN, SiTU/SwiGLU, timestep embeddings)
- `src/serve/` (OpenAI-compatible `/v1/images/generations`, `/v1/images/edits`, `/v1/load`, `/v1/unload`, `/health`)
- `desktop/` (Native Qt6 Quick Omarchy GUI)

## QPack Binary Format (`QWPK` v1)

Each packed model directory holds:
- `manifest.json` — model family, hyperparams, component files, default sampler settings
- `dit.qpack` — quantized DiT weights (`INT4_G64` / `INT6_G64` + FP16/FP32 norms/biases)
- `text_encoder.qpack` — quantized text encoder layers (`INT4_G64` + FP32 GDN/norm params + CPU FP16 `embed_tokens`)
- `vae.qpack` — FP32 VAE weights (`AutoencoderKLFlux2`, ~250 MB)
- `tokenizer.json` — HuggingFace BPE tokenizer

Binary layout per `.qpack` file:
`[4B "QWPK"][4B version=1][8B json_len][json_len B UTF-8 manifest][pad to 64B][64B-aligned tensor payloads]`
