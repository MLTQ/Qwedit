#include "core/device.h"
#include "core/qpack.h"
#include "models/moss/config.h"

#include <cstdio>
#include <filesystem>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string>

int main(int argc, char** argv) {
  std::filesystem::path model_dir;
  int device = 0;
  bool as_json = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if ((a == "--model-dir" || a == "-m") && i + 1 < argc) {
      model_dir = argv[++i];
    } else if (a == "--device" && i + 1 < argc) {
      device = std::stoi(argv[++i]);
    } else if (a == "--json") {
      as_json = true;
    } else if (a == "--help" || a == "-h") {
      std::printf("Usage: qwedit-inspect --model-dir <packed-dir> [--device 0] [--json]\n");
      return 0;
    }
  }
  if (model_dir.empty()) {
    std::fprintf(stderr, "Error: --model-dir is required\n");
    return 1;
  }

  try {
    auto manifest = qwedit::moss::MossManifest::load(model_dir);
    qwedit::core::QPackFile dit(model_dir / manifest.dit_file);
    std::size_t lora_bytes = 0;
    if (!manifest.lora_file.empty() && std::filesystem::exists(model_dir / manifest.lora_file)) {
      qwedit::core::QPackFile lora(model_dir / manifest.lora_file);
      lora_bytes = lora.file_bytes();
    }
    qwedit::core::QPackFile te(model_dir / manifest.text_encoder_file);
    qwedit::core::QPackFile vae(model_dir / manifest.vae_file);
    qwedit::core::DeviceContext ctx(device);
    auto mem = ctx.query_memory();

    const double dit_gib = dit.file_bytes() / (1024.0 * 1024.0 * 1024.0);
    const double lora_mib = lora_bytes / (1024.0 * 1024.0);
    const double te_gib = te.file_bytes() / (1024.0 * 1024.0 * 1024.0);
    const double vae_mib = vae.file_bytes() / (1024.0 * 1024.0);
    const double ws_mib = 512.0;  // shared arena (TE ping-pong / DiT 1024^2 / Tiled VAE)
    const double est_peak_gib = dit_gib + (lora_mib + vae_mib + ws_mib + 350.0) / 1024.0;

    if (as_json) {
      nlohmann::json j = {
          {"model_id", manifest.model_id},
          {"model_family", manifest.model_family},
          {"quant_mode", manifest.quant_mode},
          {"default_steps", manifest.default_steps},
          {"default_guidance", manifest.default_guidance},
          {"dit_bytes", dit.file_bytes()},
          {"text_encoder_bytes", te.file_bytes()},
          {"vae_bytes", vae.file_bytes()},
          {"estimated_peak_vram_gib", est_peak_gib},
          {"gpu",
           {{"index", mem.device_index},
            {"name", mem.device_name},
            {"sm", mem.sm_major * 10 + mem.sm_minor},
            {"total_mib", mem.total_bytes / (1024 * 1024)},
            {"free_mib", mem.free_bytes / (1024 * 1024)}}},
      };
      std::cout << j.dump(2) << "\n";
    } else {
      std::printf("Qwedit Model Inspection: %s (%s)\n", manifest.model_id.c_str(),
                  manifest.model_family.c_str());
      std::printf("  Quant Mode:       %s\n", manifest.quant_mode.c_str());
      std::printf("  Defaults:         %d steps, CFG %.1f, shift %.1f\n",
                  manifest.default_steps, manifest.default_guidance, manifest.default_shift);
      std::printf("  DiT (GPU res.):   %.2f GiB (%zu tensors)\n", dit_gib, dit.tensors().size());
      if (lora_bytes > 0) {
        std::printf("  LoRA (GPU res.):  %.1f MiB (unmerged rescaled-FP16)\n", lora_mib);
      }
      std::printf("  VAE (GPU res.):   %.1f MiB (%zu tensors)\n", vae_mib, vae.tensors().size());
      std::printf("  TE  (Pinned RAM): %.2f GiB (%zu tensors, 0 B persistent VRAM)\n",
                  te_gib, te.tensors().size());
      std::printf("  Est. Peak VRAM:   %.2f GiB (incl. ~512 MiB shared workspace + CUDA ctx)\n",
                  est_peak_gib);
      std::printf("  Target GPU %d:     %s (sm_%d%d) — %zu MiB free / %zu MiB total\n",
                  mem.device_index, mem.device_name.c_str(), mem.sm_major, mem.sm_minor,
                  mem.free_bytes / (1024 * 1024), mem.total_bytes / (1024 * 1024));
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
}
