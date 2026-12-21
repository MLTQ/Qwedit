#include "qwedit/engine.h"

#include "core/device.h"
#include "models/moss/pipeline.h"

#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace qwedit {

std::vector<GpuDeviceInfo> list_cuda_devices() {
  const auto raw = core::enumerate_cuda_devices();
  std::vector<GpuDeviceInfo> out;
  out.reserve(raw.size());
  for (const auto& d : raw) {
    GpuDeviceInfo g;
    g.device_index = d.device_index;
    g.device_name = d.device_name;
    g.sm_major = d.sm_major;
    g.sm_minor = d.sm_minor;
    g.total_bytes = d.total_bytes;
    g.free_bytes = d.free_bytes;
    g.used_bytes = d.used_bytes;
    out.push_back(std::move(g));
  }
  return out;
}

std::unique_ptr<ImageEngine> create_engine(const EngineOptions& opts) {
  const auto manifest_path = opts.model_dir / "manifest.json";
  std::ifstream ifs(manifest_path);
  if (!ifs) {
    throw std::runtime_error("create_engine: cannot open " + manifest_path.string());
  }
  nlohmann::json j;
  ifs >> j;
  const std::string family = j.value("model_family", "moss_image");
  if (family == "moss_image") {
    return std::make_unique<moss::MossImageEngine>(opts);
  }
  if (family == "qwen_image_21") {
    throw std::runtime_error(
        "Model family 'qwen_image_21' is planned as a drop-in backend (see DESIGN.md)");
  }
  throw std::runtime_error("Unsupported model_family in manifest.json: " + family);
}

}  // namespace qwedit
