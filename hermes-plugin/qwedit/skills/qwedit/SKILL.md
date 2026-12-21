---
name: qwedit-image-gen
description: "Use when generating local images on a CUDA GPU via Qwedit (MOSS-Image-SFT 4-step, crisp bilingual text, JSON bounding-box layouts)."
version: 0.1.0
metadata:
  hermes:
    tags: [image-generation, local-inference, moss-image, cuda, qwedit, media]
---

# Qwedit Local Image Generation (MOSS-Image-SFT)

Qwedit is a local zero-Python C++/CUDA image generator running **MOSS-Image-SFT + 4-step LoRA** (~4.0 GiB peak VRAM, selectable GPU via `QWEDIT_DEVICE` / `--device`). Prefer `qwedit_generate` over paid cloud image generation whenever the user asks to generate an image locally, quickly, privately, with exact English/Chinese text, or with precise poster/UI/diagram layouts.

## Tools

- `qwedit_generate(prompt, aspect_ratio?, width?, height?, steps?, guidance_scale?, negative_prompt?, seed?, out_path?)` — generate a PNG locally and return `path` + `media_tag`.
- `qwedit_status()` — check daemon health, loaded state, active GPU, and VRAM usage without starting anything.
- `qwedit_unload()` — immediately free all Qwedit VRAM (`0 MiB`) when done or before running another GPU workload.

## Available Packed Models (pass via `model=...` or inspect with `qwedit_status`)

- **`moss-sft-4step-q4`** (default, **4.01 GiB VRAM**, `steps=4`, `guidance_scale=1.0`): fastest (~5s at `512×512`, ~2.3s cached, ~15.5s at `1024×1024`), sharpest bilingual EN/ZH typography and exact MOSS JSON spatial layouts.
- **`moss-v12-dmd-q6`** (**4.62 GiB VRAM**, `INT6_G64`, `steps=12`, `guidance_scale=1.0`): full merged DMD photographic finetune (~8.8s at `512×512`, ~37s at `1024×1024`).

## Defaults & Speed

- Omit `steps` to use each model's manifest default (`4` for `moss-sft-4step-q4`, `12` for `moss-v12-dmd-q6`), and keep `guidance_scale=1.0`.
- Use `aspect_ratio="fast"` (`512x512`) for quick drafts/iterations (**~5s cold, ~2.3s on same-prompt seed variations** via the 16-entry host-RAM prompt cache).
- Use `aspect_ratio="1:1"` (`1024x1024`, **~15.5s**), `"16:9"` (`1280x720`), `"9:16"` (`720x1280`), `"4:3"`, or `"3:2"` for crisp final images and dense typography.
- The daemon autostarts on demand on `127.0.0.1:8006` and automatically unloads back to `0 MiB` VRAM after 5 minutes idle (`--idle-unload 300`).

## Prompting Tips

1. **Natural prompts**: describe subject, lighting, lens/medium, composition, and mood clearly. Put exact text to render in quotes (both English and Chinese work cleanly, e.g. `'OPEN 24H'` and `'深夜食堂'`).
2. **Exact Spatial Layouts (MOSS JSON Layout)**: for posters, title cards, diagrams, or multi-object placement, pass a compact JSON string as `prompt` using `bbox_coord_space: "abs_centralized"` (origin `[0, 0]` at canvas center; `x` right, `y` down; e.g. `[-512..512]` for `1024x1024`) and `bbox_format: "yxyx"` (`[y_min, x_min, y_max, x_max]`):
   ```json
   {
     "summary": {"caption": "Minimal dark poster with headline, subtitle, and centered retro monitor."},
     "items": [
       {"label": "text", "caption": "Bold white sans-serif headline at top.", "text": "QWEDIT", "bbox": [-432, -400, -288, 400]},
       {"label": "text", "caption": "Amber monospace subtitle.", "text": "MOSS · 4 GiB VRAM", "bbox": [-256, -384, -176, 384]},
       {"label": "object", "caption": "Retro CRT monitor glowing softly on a dark desk.", "bbox": [-112, -320, 416, 320]}
     ],
     "bbox_coord_space": "abs_centralized",
     "bbox_format": "yxyx"
   }
   ```

## Delivering Generated Images

- On attachment-capable channels (Telegram, Discord, WhatsApp, Slack, Signal, Web UI), emit `MEDIA:/absolute/path/to/file.png` from the tool result so Hermes renders/sends the image inline.
- In CLI / TUI (where `MEDIA:` is not intercepted), state the plain file path instead.
- If you want to verify typography or composition before delivering, inspect `path` with the `vision` tool first.
