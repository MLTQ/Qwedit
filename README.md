<p align="center">
  <img src="assets/banner.png" alt="Qwedit — CUDA Image Generation Engine & 3D Autobrane Studio" width="100%" />
</p>

# Qwedit

**Zero-Python C++20/CUDA image generation engine & native Qt6 studio engineered to run inside a ≤ 6 GiB VRAM budget on Turing (`sm_75`) and newer NVIDIA CUDA GPUs — with a real-time 10,000-concept 3D Autobrane & Dual SelfIE observatory.**

---

## Highlights

- **≤ 6 GiB VRAM & PCIe-Bandwidth Aware:** Keeps the entire **5.08B MOSS-Image DiT** (`INT4_G64` `2.81 GiB` or `INT6_G64` `3.97 GiB`), optional **unmerged rescaled-FP16 LoRA** (`567 MiB`, preserving sub-quantization `~1e-5` distillation deltas at full 11-bit mantissa precision), and **FP32 Flux2 VAE decoder** (`107 MiB`) **100% GPU-resident** (zero PCIe traffic during denoising), while double-buffer streaming the **Qwen3.5-9B** text encoder (`3:1` Gated DeltaNet + Full Attention) from pinned host RAM through a reusable workspace (`0 B` persistent TE VRAM).
- **Turing (`sm_75+`) Engineered:** Vectorized `INT4_G64` / `INT6_G64` per-group dequantization into a reusable FP16 scratch buffer feeding `cuBLAS` FP16 Tensor Core GEMM (FP32 accumulate), register-resident-Q WMMA FP16→FP32 tiled FlashAttention ($O(N)$ memory), FP32-state Qwen3.5 GDN prefill kernels, and strip-chunked cuDNN-free Conv2D + tiled Flux2 VAE decode.
- **Multi-GPU Selection Everywhere:** Pick any CUDA GPU via `--device <N>` (`qwedit devices` / `qwedit-serve --list-devices`), switch GPUs live via `GET /v1/devices` & `POST /v1/device`, or choose the target GPU directly from the top toolbar in the Desktop Studio.
- **4-Step Euler-Native Turbo + Dense Bilingual Text + Native JSON Layout:** Packs `OpenMOSS-Team/MOSS-Image-SFT` + `akhaliq/MOSS-Image-SFT-4-steps` (`lora.safetensors` as unmerged rescaled-FP16 `lora.qpack`) for 4-step (`CFG=1`) generation with crisp English/Chinese text rendering and native JSON bounding-box layout prompts.
- **Agent-Ready HTTP Daemon & Headless CLI:** OpenAI-compatible `POST /v1/images/generations`, `GET /health`, `GET /v1/devices`, `POST /v1/device`, instant `0 B VRAM` `POST /v1/unload` & `POST /v1/load`, optional idle auto-unload (`--idle-unload`), host-RAM prompt embedding LRU cache, and `qwedit skill install`.
- **Native Qt6 Quick Studio (`desktop/`):** Live GPU selector & VRAM gauge, history strip, keyboard-first shortcuts, xdg-desktop-portal atomic PNG saving, optional desktop accent/rounding/language integration (Linux/Wayland), and Arch `PKGBUILD`.
- **3D MOSS-Image Autobrane & Dual SelfIE Observatory (`AUTOBRANE` tab):** Real-time 60 FPS 3D visualization and intervention across 8 tapped MOSS DiT layers (`L3..L39`, semantic core at `L22/42`) on a **10,000-concept intrinsic visual manifold** (`65.72%` 25-NN domain purity, `13.1×` chance; `probe_cos = 0.976` at `L22`), with:
  - **Direct `120×60` Active Terrain & `DETAIL` Slider:** Peak-preserving max-vs-mean angular scattering (`12.5° → 1.75°`) so sharp concept ridges stay distinct at 10K density, alongside translucent `L-1/L+1` and full-stack cortical wireframes.
  - **Spatial Image Probing (`16×16` `L22` patch grid):** Hover or drag any box on a generated image to project that exact spatial region onto the 3D Autobrane in `< 1 ms`, and optionally scope steering locks to that bounding box.
  - **Interactive 3D Concept Sculpting & Orthogonal Ablation:** Drag 3D concept orbs up (`+` RMS-matched excitation) or down (`-` orthogonal residual projection) across semantic formation steps (`L14..L28`, $\sigma \ge 0.35$) with `0 B` persistent VRAM overhead.
  - **Hover-Dwell Visual SelfIE & Cross-Species Text SelfIE (`XBRG v1`):** Pausing `380 ms` on any active peak triggers non-blocking (`try_lock`, in-memory PNG) MOSS visual peak rendering directly inside the 3D hover tooltip **and** optionally translates MOSS's `L22` `[3072]` residual through prebuilt Plato's Key `XBRG v1` bridges into a companion local SelfIE-compatible LLM ([LeChatonFat](https://github.com/MLTQ/LeChatonFat) `:8007`, [Qwunner](https://github.com/MLTQ/Qwunner) `:8004`, or [Mask](https://github.com/MLTQ/Mask) `:8008`) for live English peak decoding.
- **Extensible Architecture:** Clean `qwedit::ImageEngine` interface (`include/qwedit/engine.h`) designed to host additional diffusion backends alongside `MOSS-Image`.

---

## Reference Benchmarks (8 GiB Turing-Class GPU · `sm_75`)

Measured on `OpenMOSS-Team/MOSS-Image-SFT` + `akhaliq/MOSS-Image-SFT-4-steps` (`models/moss-sft-4step-q4`: `INT4_G64` DiT + unmerged rescaled-FP16 LoRA + streamed `INT4_G64` Qwen3.5-9B + FP32 Flux2 VAE):

| Workload | Encode (Qwen3.5-9B) | Denoise (4 steps) | Decode (Flux2 VAE) | Total | Peak Engine VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`512×512` (cold prompt)** | 2.62 s | 2.01 s | 0.32 s | **4.95 s** | **4,103 MiB (4.01 GiB)** |
| **`512×512` (cached prompt)** | 0.12 ms | 2.00 s | 0.32 s | **2.32 s** | **4,103 MiB (4.01 GiB)** |
| **`1024×1024` (cold prompt)** | 2.63 s | 11.17 s | 1.67 s | **15.48 s** | **4,107 MiB (4.01 GiB)** |
| **`1024×1024` (JSON layout)** | 2.75 s | 11.87 s | 1.67 s | **16.28 s** | **4,108 MiB (4.01 GiB)** |
| **Idle after `POST /v1/unload`** | — | — | — | — | **0 MiB** |

---

## Quick Start

### 1. Build Engine & Run FP64 Kernel Oracle Tests

Use the `release` preset (`sm_75`) or `multi` preset (`sm_75;86;89`), or override `-DCMAKE_CUDA_ARCHITECTURES=native` for your local GPU:

```bash
cmake --preset release
cmake --build --preset release -j$(nproc)
CUDA_DEVICE_ORDER=PCI_BUS_ID ./build/tests/qwedit_kernel_tests
```

### 2. List & Choose a CUDA GPU

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID ./build/apps/cli/qwedit devices
# or:
CUDA_DEVICE_ORDER=PCI_BUS_ID ./build/apps/serve/qwedit-serve --list-devices
```

### 3. Pack `MOSS-Image-SFT` + 4-Step LoRA

```bash
python3 tools/pack_moss.py \
  --src models/MOSS-Image-SFT \
  --lora models/MOSS-Image-SFT-4-steps/lora.safetensors \
  --lora-mode unmerged \
  --out models/moss-sft-4step-q4 \
  --dit-quant int4_g64 --te-quant int4_g64 --steps 4 --guidance 1.0
```

Inspect geometry and VRAM budget:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID ./build/apps/inspect/qwedit-inspect \
  --model-dir models/moss-sft-4step-q4
```

### 4. Run the Agent HTTP Server (`127.0.0.1:8006`)

Pass `--device <N>` to choose which CUDA GPU loads the model (and switch GPUs at runtime via `POST /v1/device`):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID ./build/apps/serve/qwedit-serve \
  --model-dir models/moss-sft-4step-q4 \
  --device 0 --port 8006 --idle-unload 300
```

Generate via OpenAI-compatible API (pass `"response_format": "file"` to write atomically to disk without base64 overhead):

```bash
curl -s http://127.0.0.1:8006/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A neon shop sign reading \"OPEN 24H\" and \"深夜食堂\" on a rainy brick alley",
    "size": "1024x1024",
    "steps": 4,
    "out_path": "/tmp/neon.png",
    "response_format": "file"
  }'
```

Inspect GPUs, switch active GPU live, or release GPU VRAM (`0 B` engine VRAM):

```bash
curl -s http://127.0.0.1:8006/v1/devices
curl -s -X POST http://127.0.0.1:8006/v1/device -H "Content-Type: application/json" -d '{"device": 1, "load": true}'
curl -s -X POST http://127.0.0.1:8006/v1/unload
```

### 5. Standalone CLI & Agent Skill

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID ./build/apps/cli/qwedit generate \
  --model-dir models/moss-sft-4step-q4 \
  --device 0 \
  --prompt "A studio macro photo of a mechanical keyboard" \
  --width 1024 --height 1024 --out out.png --json

# Install agent skill
./build/apps/cli/qwedit skill install
```

### 6. Build & Launch Native Qt6 Desktop Studio

```bash
./desktop/bin/build     # builds desktop/build/qwedit
./desktop/bin/test      # runs offscreen Qt6 unit tests
./desktop/bin/install   # optional: installs /usr/bin/qwedit + launcher entry via makepkg -fsi
```

### Keyboard Shortcuts (Desktop Studio)

| Shortcut | Action |
| :--- | :--- |
| `1` / `2` | Switch between **STUDIO** and **AUTOBRANE** tabs |
| `Ctrl+Enter` / `Space` | Generate / Cancel |
| `Ctrl+S` | Save PNG (via xdg-desktop-portal, atomic write) |
| `L` | Load / Unload GPU VRAM (`0 B`) |
| `C` | Copy agent `curl` command |
| `[` / `]` | Previous / Next history image |
| `G` | Toggle Server Console logs |
| `?` | Show shortcuts overlay |
| `Escape` | Close overlay / unfocus text input |
| `Q` | Quit |

### 7. MOSS Autobrane Packs, Bridges & HTTP Endpoints

Prebuilt 10,000-concept `XBRN v1` packs and `XBRG v1` cross-species SelfIE bridges are included in `results/autobrane/` so the `AUTOBRANE` tab works out of the box:

- **10K Intrinsic Visual Packs:** `moss-v12-dmd-visual-10k-autobrane.bin`, `moss-sft-4step-visual-10k-autobrane.bin`
- **Cross-Modal 10K Packs:** `moss-v12-dmd-fhk-10k-xenobrane.bin`, `moss-sft-4step-fhk-10k-xenobrane.bin`
- **Cross-Species Text SelfIE Bridges (`XBRG v1`):** `bridge_moss_to_lechaton.bin`, `bridge_moss_to_qwunner.bin`, `bridge_moss_to_mask.bin`
- **Autobrane HTTP API (`qwedit-serve`):**
  - `GET /v1/autobrane/last_run?since_step=0&include_spatial=1` — step-by-step 8-tap DiT activations + `16×16` `L22` spatial patch grid
  - `GET` / `POST /v1/autobrane/sculpt_locks` — manage active excitation / orthogonal ablation steering locks (optional normalized spatial `box` + `sigma_min/sigma_max` gating)
  - `POST /v1/autobrane/extract` — fast 256×256 DiT probe returning exact 8-tap residual vectors for free-form concept queries
  - `POST /v1/autobrane/render_peak` — Visual SelfIE peak renderer (`try_lock: true`, `save_file: false` supported for non-blocking hover tooltips)

To rebuild the 10K visual bank, packs, or bridges from scratch, see `tools/build_moss_visual_10k_bank.py`, `tools/build_moss_visual_10k_packs.py`, and `tools/build_moss_selfie_bridges.py`.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
