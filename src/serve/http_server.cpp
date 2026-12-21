#include "serve/http_server.h"

#include "core/png_io.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <sstream>

namespace qwedit::serve {

struct HttpServer::Impl {
  httplib::Server svr;
};

namespace {

bool parse_size(const std::string& s, std::int32_t& w, std::int32_t& h) {
  auto pos = s.find('x');
  if (pos == std::string::npos) pos = s.find('X');
  if (pos == std::string::npos) return false;
  try {
    w = std::stoi(s.substr(0, pos));
    h = std::stoi(s.substr(pos + 1));
    return w > 0 && h > 0;
  } catch (...) {
    return false;
  }
}

std::string timestamp_filename(std::uint64_t seed) {
  auto now = std::chrono::system_clock::now();
  std::time_t tt = std::chrono::system_clock::to_time_t(now);
  std::tm tm{};
  localtime_r(&tt, &tm);
  std::ostringstream oss;
  oss << "qwedit_" << std::put_time(&tm, "%Y%m%d_%H%M%S") << "_" << (seed % 100000) << ".png";
  return oss.str();
}

}  // namespace

HttpServer::HttpServer(std::unique_ptr<ImageEngine> engine, ServerConfig cfg)
    : engine_(std::move(engine)),
      cfg_(std::move(cfg)),
      last_activity_(std::chrono::steady_clock::now()),
      impl_(std::make_unique<Impl>()) {}

HttpServer::~HttpServer() {
  stop();
  if (idle_thread_.joinable()) idle_thread_.join();
}

void HttpServer::stop() {
  stopping_.store(true);
  if (impl_) impl_->svr.stop();
}

void HttpServer::idle_watcher_loop() {
  while (!stopping_.load()) {
    std::this_thread::sleep_for(std::chrono::seconds(2));
    if (stopping_.load() || cfg_.idle_unload_seconds <= 0) continue;
    bool should_unload = false;
    {
      std::lock_guard<std::mutex> lk(status_mu_);
      if (!busy_ && engine_->is_loaded()) {
        const auto idle_s = std::chrono::duration_cast<std::chrono::seconds>(
                                std::chrono::steady_clock::now() - last_activity_)
                                .count();
        if (idle_s >= cfg_.idle_unload_seconds) should_unload = true;
      }
    }
    if (should_unload) {
      std::fprintf(stderr, "[qwedit-serve] Idle timeout (%ds) reached — unloading VRAM\n",
                   cfg_.idle_unload_seconds);
      try {
        engine_->unload();
      } catch (...) {
      }
    }
  }
}

int HttpServer::run() {
  auto& svr = impl_->svr;

  auto devices_to_json = []() {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& d : list_cuda_devices()) {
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
    return arr;
  };

  svr.Get("/health", [this, devices_to_json](const httplib::Request&, httplib::Response& res) {
    const auto st = engine_->stats();
    const auto ab = engine_->last_autobrane_run();
    const auto locks = engine_->get_sculpt_locks();
    bool busy = false;
    ProgressEvent prog;
    {
      std::lock_guard<std::mutex> lk(status_mu_);
      busy = busy_;
      prog = last_progress_;
    }
    nlohmann::json j = {
        {"status", "ok"},
        {"loaded", st.loaded},
        {"busy", busy},
        {"model_id", st.model_id},
        {"model_family", st.model_family},
        {"quant_mode", st.quant_mode},
        {"default_steps", st.default_steps},
        {"default_guidance", st.default_guidance},
        {"idle_unload_seconds", cfg_.idle_unload_seconds},
        {"autobrane",
         {{"run_id", ab.run_id},
          {"step_count", ab.frames.size()},
          {"complete", ab.complete},
          {"has_spatial_grid", !ab.spatial_grid_fp16.empty()},
          {"lock_count", locks.size()}}},
        {"progress",
         {{"stage", prog.stage},
          {"step", prog.step},
          {"total_steps", prog.total_steps},
          {"elapsed_ms", prog.elapsed_ms},
          {"message", prog.message}}},
        {"gpu",
         {{"index", st.device_index},
          {"name", st.device_name},
          {"total_mib", st.total_bytes / (1024.0 * 1024.0)},
          {"free_mib", st.free_bytes / (1024.0 * 1024.0)},
          {"used_mib", st.used_bytes / (1024.0 * 1024.0)},
          {"engine_mib", st.engine_bytes / (1024.0 * 1024.0)}}},
        {"devices", devices_to_json()},
    };
    res.set_content(j.dump(), "application/json");
  });

  svr.Get("/v1/devices", [this, devices_to_json](const httplib::Request&, httplib::Response& res) {
    const auto st = engine_->stats();
    nlohmann::json j = {
        {"ok", true},
        {"active_device", st.device_index},
        {"devices", devices_to_json()},
    };
    res.set_content(j.dump(), "application/json");
  });

  svr.Post("/v1/device", [this](const httplib::Request& req, httplib::Response& res) {
    {
      std::lock_guard<std::mutex> lk(status_mu_);
      if (busy_) {
        res.status = 409;
        res.set_content(nlohmann::json{{"ok", false}, {"error", "Cannot switch GPU while generation is running"}}.dump(),
                        "application/json");
        return;
      }
    }
    try {
      const auto body = req.body.empty() ? nlohmann::json::object() : nlohmann::json::parse(req.body);
      if (!body.contains("device") || !body["device"].is_number_integer()) {
        res.status = 400;
        res.set_content(nlohmann::json{{"ok", false}, {"error", "Missing integer `device`"}}.dump(),
                        "application/json");
        return;
      }
      const std::int32_t dev = body["device"].get<std::int32_t>();
      const bool reload = body.value("load", true);
      engine_->set_device(dev, reload);
      {
        std::lock_guard<std::mutex> lk(status_mu_);
        last_activity_ = std::chrono::steady_clock::now();
      }
      const auto st = engine_->stats();
      nlohmann::json j = {{"ok", true},
                          {"device", st.device_index},
                          {"name", st.device_name},
                          {"loaded", st.loaded},
                          {"engine_mib", st.engine_bytes / (1024.0 * 1024.0)}};
      res.set_content(j.dump(), "application/json");
    } catch (const std::exception& e) {
      res.status = 500;
      res.set_content(nlohmann::json{{"ok", false}, {"error", e.what()}}.dump(),
                      "application/json");
    }
  });

  svr.Get("/v1/models", [this](const httplib::Request&, httplib::Response& res) {
    const auto st = engine_->stats();
    nlohmann::json j = {
        {"object", "list"},
        {"data",
         {{{"id", st.model_id},
           {"object", "model"},
           {"owned_by", "qwedit"},
           {"family", st.model_family},
           {"quant_mode", st.quant_mode}}}},
    };
    res.set_content(j.dump(), "application/json");
  });

  svr.Post("/v1/load", [this](const httplib::Request& req, httplib::Response& res) {
    try {
      if (!req.body.empty()) {
        const auto body = nlohmann::json::parse(req.body);
        if (body.contains("device") && body["device"].is_number_integer()) {
          engine_->set_device(body["device"].get<std::int32_t>(), /*reload_if_loaded=*/false);
        }
      }
      engine_->load();
      {
        std::lock_guard<std::mutex> lk(status_mu_);
        last_activity_ = std::chrono::steady_clock::now();
      }
      const auto st = engine_->stats();
      nlohmann::json j = {{"ok", true},
                          {"device", st.device_index},
                          {"name", st.device_name},
                          {"loaded", st.loaded},
                          {"engine_mib", st.engine_bytes / (1024.0 * 1024.0)}};
      res.set_content(j.dump(), "application/json");
    } catch (const std::exception& e) {
      res.status = 500;
      res.set_content(nlohmann::json{{"ok", false}, {"error", e.what()}}.dump(),
                      "application/json");
    }
  });

  svr.Post("/v1/unload", [this](const httplib::Request&, httplib::Response& res) {
    try {
      engine_->unload();
      const auto st = engine_->stats();
      nlohmann::json j = {{"ok", true},
                          {"loaded", st.loaded},
                          {"engine_mib", st.engine_bytes / (1024.0 * 1024.0)}};
      res.set_content(j.dump(), "application/json");
    } catch (const std::exception& e) {
      res.status = 500;
      res.set_content(nlohmann::json{{"ok", false}, {"error", e.what()}}.dump(),
                      "application/json");
    }
  });

  svr.Post("/v1/cancel", [this](const httplib::Request&, httplib::Response& res) {
    cancel_requested_.store(true);
    res.set_content(nlohmann::json{{"ok", true}}.dump(), "application/json");
  });

  svr.Post("/v1/images/generations", [this](const httplib::Request& req, httplib::Response& res) {
    nlohmann::json body;
    try {
      body = nlohmann::json::parse(req.body);
    } catch (const std::exception& e) {
      res.status = 400;
      res.set_content(nlohmann::json{{"error", {{"message", e.what()}}}}.dump(),
                      "application/json");
      return;
    }

    GenerateRequest greq;
    greq.prompt = body.value("prompt", "");
    if (greq.prompt.empty()) {
      res.status = 400;
      res.set_content(nlohmann::json{{"error", {{"message", "Missing `prompt`"}}}}.dump(),
                      "application/json");
      return;
    }
    greq.negative_prompt = body.value("negative_prompt", "");
    if (body.contains("size") && body["size"].is_string()) {
      parse_size(body["size"].get<std::string>(), greq.width, greq.height);
    }
    if (body.contains("width")) greq.width = body["width"].get<std::int32_t>();
    if (body.contains("height")) greq.height = body["height"].get<std::int32_t>();
    if (body.contains("steps")) greq.steps = body["steps"].get<std::int32_t>();
    if (body.contains("guidance_scale")) greq.guidance_scale = body["guidance_scale"].get<float>();
    if (body.contains("cfg")) greq.guidance_scale = body["cfg"].get<float>();
    if (body.contains("shift")) greq.shift = body["shift"].get<float>();
    if (body.contains("seed") && !body["seed"].is_null()) {
      greq.seed = body["seed"].get<std::uint64_t>();
      greq.seed_specified = true;
    }

    const std::string response_format = body.value("response_format", "b64_json");
    const std::string out_path_str = body.value("out_path", "");

    cancel_requested_.store(false);
    {
      std::lock_guard<std::mutex> lk(status_mu_);
      busy_ = true;
      last_progress_ = {"encode", 0, greq.steps, 0.0, "Starting..."};
      last_activity_ = std::chrono::steady_clock::now();
    }

    try {
      auto progress_cb = [this](const ProgressEvent& ev) {
        {
          std::lock_guard<std::mutex> lk(status_mu_);
          last_progress_ = ev;
        }
        return !cancel_requested_.load();
      };

      auto result = engine_->generate(greq, progress_cb);
      auto png_bytes = core::encode_png_bytes(result.image);

      std::string saved_path;
      if (!out_path_str.empty()) {
        std::filesystem::path p(out_path_str);
        core::write_png_atomic(p, result.image);
        saved_path = std::filesystem::absolute(p).string();
      } else if (response_format == "file" || !cfg_.output_dir.empty()) {
        std::filesystem::create_directories(cfg_.output_dir);
        auto p = cfg_.output_dir / timestamp_filename(result.seed);
        core::write_png_atomic(p, result.image);
        saved_path = std::filesystem::absolute(p).string();
      }

      nlohmann::json item = nlohmann::json::object();
      if (response_format != "file") {
        item["b64_json"] = core::base64_encode(png_bytes.data(), png_bytes.size());
      }
      if (!saved_path.empty()) {
        item["path"] = saved_path;
        engine_->set_last_autobrane_image_path(saved_path);
      }

      nlohmann::json resp = {
          {"created", static_cast<std::int64_t>(std::time(nullptr))},
          {"data", nlohmann::json::array({item})},
          {"qwedit",
           {{"seed", result.seed},
            {"width", result.image.width},
            {"height", result.image.height},
            {"steps", result.steps_used},
            {"encode_ms", result.encode_ms},
            {"denoise_ms", result.denoise_ms},
            {"decode_ms", result.decode_ms},
            {"total_ms", result.total_ms},
            {"peak_vram_mib", result.peak_vram_bytes / (1024.0 * 1024.0)}}},
      };
      res.set_content(resp.dump(), "application/json");
    } catch (const std::exception& e) {
      res.status = 500;
      res.set_content(nlohmann::json{{"error", {{"message", e.what()}}}}.dump(),
                      "application/json");
    }

    {
      std::lock_guard<std::mutex> lk(status_mu_);
      busy_ = false;
      last_activity_ = std::chrono::steady_clock::now();
    }
  });

  // --- Autobrane Telemetry, Concept Sculpting, Live Extraction & Visual SelfIE ---
  svr.Get("/v1/autobrane/last_run", [this](const httplib::Request& req, httplib::Response& res) {
    const auto snap = engine_->last_autobrane_run();
    const bool include_spatial =
        !req.has_param("include_spatial") || req.get_param_value("include_spatial") != "0";
    std::int32_t since_step = 0;
    if (req.has_param("since_step")) {
      try {
        since_step = std::stoi(req.get_param_value("since_step"));
      } catch (...) {
        since_step = 0;
      }
    }

    nlohmann::json frames_arr = nlohmann::json::array();
    for (const auto& f : snap.frames) {
      if (f.step_index < since_step) continue;
      frames_arr.push_back({
          {"step", f.step_index},
          {"total_steps", f.total_steps},
          {"sigma", f.sigma},
          {"timestep", f.timestep},
          {"taps_f16_b64",
           core::base64_encode(reinterpret_cast<const std::uint8_t*>(f.taps_fp16.data()),
                               f.taps_fp16.size() * sizeof(std::uint16_t))},
      });
    }

    nlohmann::json j = {
        {"run_id", snap.run_id},
        {"prompt", snap.prompt},
        {"negative_prompt", snap.negative_prompt},
        {"image_path", snap.image_path},
        {"seed", snap.seed},
        {"width", snap.width},
        {"height", snap.height},
        {"hidden_dim", snap.hidden_dim},
        {"num_layers", snap.num_layers},
        {"tap_layers", snap.tap_layers},
        {"spatial_layer", snap.spatial_layer},
        {"spatial_grid_h", snap.spatial_grid_h},
        {"spatial_grid_w", snap.spatial_grid_w},
        {"total_frames", snap.frames.size()},
        {"complete", snap.complete},
        {"frames", std::move(frames_arr)},
    };
    if (include_spatial && !snap.spatial_grid_fp16.empty()) {
      j["spatial_grid_f16_b64"] = core::base64_encode(
          reinterpret_cast<const std::uint8_t*>(snap.spatial_grid_fp16.data()),
          snap.spatial_grid_fp16.size() * sizeof(std::uint16_t));
    }
    res.set_content(j.dump(), "application/json");
  });

  svr.Get("/v1/autobrane/sculpt_locks", [this](const httplib::Request&, httplib::Response& res) {
    const auto locks = engine_->get_sculpt_locks();
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& lk : locks) {
      arr.push_back({
          {"id", lk.id},
          {"label", lk.label},
          {"strength", lk.strength},
          {"ablate", lk.ablate},
          {"layer_min", lk.layer_min},
          {"layer_max", lk.layer_max},
          {"apply_image", lk.apply_image},
          {"apply_text", lk.apply_text},
          {"box", {lk.box_x0, lk.box_y0, lk.box_x1, lk.box_y1}},
      });
    }
    res.set_content(nlohmann::json{{"ok", true}, {"count", arr.size()}, {"locks", arr}}.dump(),
                    "application/json");
  });

  svr.Post("/v1/autobrane/sculpt_locks", [this](const httplib::Request& req, httplib::Response& res) {
    nlohmann::json body;
    try {
      body = nlohmann::json::parse(req.body);
    } catch (const std::exception& e) {
      res.status = 400;
      res.set_content(nlohmann::json{{"ok", false}, {"error", e.what()}}.dump(),
                      "application/json");
      return;
    }

    std::vector<AutobraneSteerLock> next_locks;
    if (body.contains("locks") && body["locks"].is_array()) {
      for (const auto& item : body["locks"]) {
        if (!item.is_object()) continue;
        AutobraneSteerLock lk;
        lk.id = item.value("id", "");
        lk.label = item.value("label", "");
        lk.strength = item.value("strength", 0.0f);
        lk.ablate = item.value("ablate", false);
        lk.layer_min = item.value("layer_min", 14);
        lk.layer_max = item.value("layer_max", 28);
        lk.apply_image = item.value("apply_image", true);
        lk.apply_text = item.value("apply_text", false);
        lk.sigma_min = item.value("sigma_min", 0.35f);
        lk.sigma_max = item.value("sigma_max", 2.0f);
        if (item.contains("box") && item["box"].is_array() && item["box"].size() == 4) {
          lk.box_x0 = item["box"][0].get<float>();
          lk.box_y0 = item["box"][1].get<float>();
          lk.box_x1 = item["box"][2].get<float>();
          lk.box_y1 = item["box"][3].get<float>();
        }
        if (item.contains("direction_f32_b64") && item["direction_f32_b64"].is_string()) {
          const auto raw = core::base64_decode(item["direction_f32_b64"].get<std::string>());
          if (raw.size() >= sizeof(float) && (raw.size() % sizeof(float)) == 0) {
            lk.direction.resize(raw.size() / sizeof(float));
            std::memcpy(lk.direction.data(), raw.data(), raw.size());
          }
        } else if (item.contains("direction") && item["direction"].is_array()) {
          lk.direction = item["direction"].get<std::vector<float>>();
        }
        if (!lk.direction.empty()) {
          next_locks.push_back(std::move(lk));
        }
      }
    }
    engine_->set_sculpt_locks(next_locks);
    res.set_content(nlohmann::json{{"ok", true}, {"count", next_locks.size()}}.dump(),
                    "application/json");
  });

  svr.Post("/v1/autobrane/extract", [this](const httplib::Request& req, httplib::Response& res) {
    nlohmann::json body;
    try {
      body = nlohmann::json::parse(req.body);
    } catch (const std::exception& e) {
      res.status = 400;
      res.set_content(nlohmann::json{{"ok", false}, {"error", e.what()}}.dump(),
                      "application/json");
      return;
    }

    std::vector<std::string> prompts;
    if (body.contains("prompts") && body["prompts"].is_array()) {
      for (const auto& p : body["prompts"]) {
        if (p.is_string()) prompts.push_back(p.get<std::string>());
      }
    } else if (body.contains("prompt") && body["prompt"].is_string()) {
      prompts.push_back(body["prompt"].get<std::string>());
    }
    if (prompts.empty()) {
      res.status = 400;
      res.set_content(nlohmann::json{{"ok", false}, {"error", "Missing prompt or prompts"}}.dump(),
                      "application/json");
      return;
    }

    try {
      std::vector<std::int32_t> tap_layers;
      std::int32_t hidden_dim = 0;
      std::vector<std::uint16_t> all_taps;
      for (const auto& p : prompts) {
        auto taps = engine_->extract_concept_taps(p, &tap_layers, &hidden_dim);
        all_taps.insert(all_taps.end(), taps.begin(), taps.end());
      }
      nlohmann::json resp = {
          {"ok", true},
          {"count", prompts.size()},
          {"num_taps", tap_layers.size()},
          {"hidden_dim", hidden_dim},
          {"tap_layers", tap_layers},
          {"taps_f16_b64",
           core::base64_encode(reinterpret_cast<const std::uint8_t*>(all_taps.data()),
                               all_taps.size() * sizeof(std::uint16_t))},
      };
      res.set_content(resp.dump(), "application/json");
    } catch (const std::exception& e) {
      res.status = 500;
      res.set_content(nlohmann::json{{"ok", false}, {"error", e.what()}}.dump(),
                      "application/json");
    }
  });

  svr.Post("/v1/autobrane/render_peak", [this](const httplib::Request& req, httplib::Response& res) {
    nlohmann::json body;
    try {
      body = nlohmann::json::parse(req.body);
    } catch (const std::exception& e) {
      res.status = 400;
      res.set_content(nlohmann::json{{"ok", false}, {"error", e.what()}}.dump(),
                      "application/json");
      return;
    }

    std::vector<float> dir;
    if (body.contains("direction_f32_b64") && body["direction_f32_b64"].is_string()) {
      const auto raw = core::base64_decode(body["direction_f32_b64"].get<std::string>());
      if (raw.size() >= sizeof(float) && (raw.size() % sizeof(float)) == 0) {
        dir.resize(raw.size() / sizeof(float));
        std::memcpy(dir.data(), raw.data(), raw.size());
      }
    } else if (body.contains("direction") && body["direction"].is_array()) {
      dir = body["direction"].get<std::vector<float>>();
    }
    if (dir.empty()) {
      res.status = 400;
      res.set_content(nlohmann::json{{"ok", false}, {"error", "Missing direction"}}.dump(),
                      "application/json");
      return;
    }

    const float strength = body.value("strength", 0.42f);
    const std::int32_t width = body.value("width", 384);
    const std::int32_t height = body.value("height", 384);
    const std::uint64_t seed = body.value("seed", 424242ULL);
    const std::int32_t steps = body.value("steps", 4);
    const bool try_lock = body.value("try_lock", false);
    const bool save_file = body.value("save_file", true);
    const std::string base_prompt = body.value("prompt", std::string("A detailed photograph of a scene"));
    const std::int32_t layer_min = body.value("layer_min", 14);
    const std::int32_t layer_max = body.value("layer_max", 28);
    const float sigma_min = body.value("sigma_min", 0.45f);
    const bool apply_image = body.value("apply_image", true);
    const bool apply_text = body.value("apply_text", false);

    try {
      bool busy = false;
      auto result = engine_->render_peak_visual_selfie(dir, strength, width, height, seed, steps,
                                                       try_lock, &busy, base_prompt, layer_min,
                                                       layer_max, sigma_min, apply_image,
                                                       apply_text);
      if (busy) {
        res.set_content(nlohmann::json{{"ok", false}, {"busy", true}}.dump(), "application/json");
        return;
      }
      std::string saved_path;
      if (save_file) {
        std::filesystem::create_directories(cfg_.output_dir);
        auto p = cfg_.output_dir / ("peak_" + timestamp_filename(result.seed));
        core::write_png_atomic(p, result.image);
        saved_path = std::filesystem::absolute(p).string();
      }
      auto png_bytes = core::encode_png_bytes(result.image);

      nlohmann::json resp = {
          {"ok", true},
          {"path", saved_path},
          {"b64_json", core::base64_encode(png_bytes.data(), png_bytes.size())},
          {"seed", result.seed},
          {"width", result.image.width},
          {"height", result.image.height},
          {"total_ms", result.total_ms},
      };
      res.set_content(resp.dump(), "application/json");
    } catch (const std::exception& e) {
      res.status = 500;
      res.set_content(nlohmann::json{{"ok", false}, {"error", e.what()}}.dump(),
                      "application/json");
    }
  });

  // Only set SO_REUSEADDR (never SO_REUSEPORT) so port collisions fail fast instead of silently
  // sharing a port with another local daemon.
  svr.set_socket_options([](socket_t sock) {
    int yes = 1;
    setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const void*>(&yes), sizeof(yes));
  });

  if (!svr.bind_to_port(cfg_.host, cfg_.port)) {
    std::fprintf(stderr, "[qwedit-serve] Error: failed to bind http://%s:%d (port already in use?)\n",
                 cfg_.host.c_str(), cfg_.port);
    return 1;
  }

  if (cfg_.idle_unload_seconds > 0) {
    idle_thread_ = std::thread([this] { idle_watcher_loop(); });
  }

  std::fprintf(stderr, "[qwedit-serve] Listening on http://%s:%d (model=%s, loaded=%s)\n",
               cfg_.host.c_str(), cfg_.port, engine_->model_id().c_str(),
               engine_->is_loaded() ? "yes" : "no");
  const bool ok = svr.listen_after_bind();
  return ok ? 0 : 1;
}

}  // namespace qwedit::serve
