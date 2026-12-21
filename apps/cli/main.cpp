#include "core/png_io.h"
#include "qwedit/engine.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string>

namespace {

void print_usage() {
  std::printf(
      "Usage:\n"
      "  qwedit generate --model-dir <dir> --prompt <text> --out <file.png>\n"
      "                  [--width 1024] [--height 1024] [--steps 0] [--cfg -1]\n"
      "                  [--seed N] [--device 0] [--max-vram-mib 5888] [--json]\n"
      "  qwedit devices [--json]\n"
      "  qwedit skill install [--dest <dir>]\n");
}

int install_skill(const std::filesystem::path& dest_dir) {
  const auto skill_dir = dest_dir / "qwedit";
  std::filesystem::create_directories(skill_dir);
  const auto skill_md = skill_dir / "SKILL.md";
  std::ofstream ofs(skill_md, std::ios::trunc);
  if (!ofs) {
    std::fprintf(stderr, "Error: cannot write %s\n", skill_md.c_str());
    return 1;
  }
  ofs << R"(---
name: qwedit
description: Generate images locally on any CUDA GPU via qwedit-serve or qwedit CLI using MOSS-Image (fast 4-step T2I, dense bilingual text, native JSON bounding-box layout).
---

# Qwedit Local Image Generation

## Fast HTTP API (preferred when `qwedit-serve` is running on `127.0.0.1:8006`)

Check health, available GPUs, and VRAM:
```bash
curl -s http://127.0.0.1:8006/health
curl -s http://127.0.0.1:8006/v1/devices
```

Switch active GPU at runtime:
```bash
curl -s -X POST http://127.0.0.1:8006/v1/device \
  -H "Content-Type: application/json" -d '{"device": 0, "load": true}'
```

Generate an image (OpenAI-compatible endpoint, plus `out_path` extension to write directly to disk):
```bash
curl -s http://127.0.0.1:8006/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A neon shop sign reading \"OPEN 24H\" on a rainy brick alley",
    "size": "1024x1024",
    "steps": 4,
    "out_path": "/tmp/generated.png",
    "response_format": "file"
  }'
```

Free GPU VRAM immediately when done (0 B VRAM):
```bash
curl -s -X POST http://127.0.0.1:8006/v1/unload
```

## Native JSON Layout Prompts (exact spatial placement)

Pass a JSON string as `prompt` with `bbox_format: "yxyx"` and `bbox_coord_space: "abs_centralized"` (origin `[0, 0]` at canvas center; `x` right, `y` down; e.g. `[-512..512]` for `1024x1024`):
```json
{
  "summary": {"caption": "Minimal dark poster with headline and glowing monitor."},
  "items": [
    {"label": "text", "caption": "Bold white title", "text": "QWEDIT", "bbox": [-432, -400, -288, 400]},
    {"label": "object", "caption": "Retro CRT monitor", "bbox": [-112, -320, 416, 320]}
  ],
  "bbox_coord_space": "abs_centralized",
  "bbox_format": "yxyx"
}
```

## Standalone CLI (if daemon is not running)
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID ./build/apps/cli/qwedit devices
CUDA_DEVICE_ORDER=PCI_BUS_ID ./build/apps/cli/qwedit generate \
  --model-dir models/moss-sft-4step-q4 \
  --device 0 \
  --prompt "A studio macro photo of a mechanical keyboard" \
  --width 1024 --height 1024 --out /tmp/out.png --json
```
)";
  std::printf("Installed agent skill to %s\n", skill_md.c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage();
    return 1;
  }

  std::string cmd = argv[1];
  if (cmd == "--help" || cmd == "-h") {
    print_usage();
    return 0;
  }

  if (cmd == "devices") {
    bool as_json = false;
    for (int i = 2; i < argc; ++i) {
      if (std::string(argv[i]) == "--json") as_json = true;
    }
    const auto devs = qwedit::list_cuda_devices();
    if (as_json) {
      nlohmann::json arr = nlohmann::json::array();
      for (const auto& d : devs) {
        arr.push_back({
            {"index", d.device_index},
            {"name", d.device_name},
            {"sm_major", d.sm_major},
            {"sm_minor", d.sm_minor},
            {"total_mib", d.total_bytes / (1024.0 * 1024.0)},
            {"free_mib", d.free_bytes / (1024.0 * 1024.0)},
            {"used_mib", d.used_bytes / (1024.0 * 1024.0)},
        });
      }
      std::printf("%s\n", nlohmann::json{{"devices", arr}}.dump().c_str());
    } else if (devs.empty()) {
      std::printf("No CUDA devices detected.\n");
      return 1;
    } else {
      for (const auto& d : devs) {
        std::printf("GPU %d: %s (sm_%d%d) — %.1f / %.1f GiB free\n",
                    d.device_index, d.device_name.c_str(), d.sm_major, d.sm_minor,
                    d.free_bytes / (1024.0 * 1024.0 * 1024.0),
                    d.total_bytes / (1024.0 * 1024.0 * 1024.0));
      }
    }
    return 0;
  }

  if (cmd == "skill" && argc >= 3 && std::string(argv[2]) == "install") {
    const char* home = std::getenv("HOME");
    std::filesystem::path dest =
        home ? (std::filesystem::path(home) / ".gemini/config/skills") : std::filesystem::path(".");
    for (int i = 3; i < argc; ++i) {
      if (std::string(argv[i]) == "--dest" && i + 1 < argc) dest = argv[++i];
    }
    return install_skill(dest);
  }

  if (cmd != "generate") {
    std::fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
    print_usage();
    return 1;
  }

  qwedit::EngineOptions opts;
  qwedit::GenerateRequest req;
  std::filesystem::path out_path = "output.png";
  bool as_json = false;

  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if ((a == "--model-dir" || a == "-m") && i + 1 < argc) {
      opts.model_dir = argv[++i];
    } else if ((a == "--prompt" || a == "-p") && i + 1 < argc) {
      req.prompt = argv[++i];
    } else if (a == "--neg" && i + 1 < argc) {
      req.negative_prompt = argv[++i];
    } else if ((a == "--out" || a == "-o") && i + 1 < argc) {
      out_path = argv[++i];
    } else if ((a == "--width" || a == "-W") && i + 1 < argc) {
      req.width = std::stoi(argv[++i]);
    } else if ((a == "--height" || a == "-H") && i + 1 < argc) {
      req.height = std::stoi(argv[++i]);
    } else if (a == "--steps" && i + 1 < argc) {
      req.steps = std::stoi(argv[++i]);
    } else if ((a == "--cfg" || a == "--guidance") && i + 1 < argc) {
      req.guidance_scale = std::stof(argv[++i]);
    } else if (a == "--shift" && i + 1 < argc) {
      req.shift = std::stof(argv[++i]);
    } else if (a == "--seed" && i + 1 < argc) {
      req.seed = std::stoull(argv[++i]);
      req.seed_specified = true;
    } else if (a == "--device" && i + 1 < argc) {
      opts.device_index = std::stoi(argv[++i]);
    } else if (a == "--max-vram-mib" && i + 1 < argc) {
      opts.max_vram_bytes = static_cast<std::size_t>(std::stoull(argv[++i])) * 1024 * 1024;
    } else if (a == "--json") {
      as_json = true;
    }
  }

  if (opts.model_dir.empty() || req.prompt.empty()) {
    std::fprintf(stderr, "Error: --model-dir and --prompt are required\n");
    return 1;
  }

  try {
    auto engine = qwedit::create_engine(opts);
    auto progress = [&](const qwedit::ProgressEvent& ev) {
      if (!as_json) {
        std::fprintf(stderr, "\r[%s] %d/%d (%.1fs) %s          ",
                     ev.stage.c_str(), ev.step, ev.total_steps, ev.elapsed_ms / 1000.0,
                     ev.message.c_str());
        std::fflush(stderr);
      }
      return true;
    };

    auto res = engine->generate(req, progress);
    if (!as_json) std::fprintf(stderr, "\n");
    qwedit::core::write_png_atomic(out_path, res.image);

    if (as_json) {
      nlohmann::json j = {
          {"ok", true},
          {"path", std::filesystem::absolute(out_path).string()},
          {"width", res.image.width},
          {"height", res.image.height},
          {"seed", res.seed},
          {"steps", res.steps_used},
          {"encode_ms", res.encode_ms},
          {"denoise_ms", res.denoise_ms},
          {"decode_ms", res.decode_ms},
          {"total_ms", res.total_ms},
          {"peak_vram_mib", res.peak_vram_bytes / (1024.0 * 1024.0)},
      };
      std::cout << j.dump() << "\n";
    } else {
      std::printf("Saved %s (%dx%d, seed=%llu, %d steps)\n", out_path.c_str(), res.image.width,
                  res.image.height, static_cast<unsigned long long>(res.seed), res.steps_used);
      std::printf("  encode=%.2fs  denoise=%.2fs  decode=%.2fs  total=%.2fs  peak_vram=%.0f MiB\n",
                  res.encode_ms / 1000.0, res.denoise_ms / 1000.0, res.decode_ms / 1000.0,
                  res.total_ms / 1000.0, res.peak_vram_bytes / (1024.0 * 1024.0));
    }
    return 0;
  } catch (const std::exception& e) {
    if (as_json) {
      nlohmann::json j = {{"ok", false}, {"error", e.what()}};
      std::cout << j.dump() << "\n";
    } else {
      std::fprintf(stderr, "\nError: %s\n", e.what());
    }
    return 1;
  }
}
