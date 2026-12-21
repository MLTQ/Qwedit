#include "qwedit/engine.h"
#include "serve/http_server.h"

#include <csignal>
#include <cstdio>
#include <filesystem>
#include <string>

namespace {
qwedit::serve::HttpServer* g_server = nullptr;
void handle_signal(int) {
  if (g_server) g_server->stop();
}
}  // namespace

int main(int argc, char** argv) {
  qwedit::EngineOptions eopts;
  qwedit::serve::ServerConfig scfg;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if ((a == "--model-dir" || a == "-m") && i + 1 < argc) {
      eopts.model_dir = argv[++i];
    } else if (a == "--host" && i + 1 < argc) {
      scfg.host = argv[++i];
    } else if (a == "--port" && i + 1 < argc) {
      scfg.port = std::stoi(argv[++i]);
    } else if (a == "--device" && i + 1 < argc) {
      eopts.device_index = std::stoi(argv[++i]);
    } else if (a == "--max-vram-mib" && i + 1 < argc) {
      eopts.max_vram_bytes = static_cast<std::size_t>(std::stoull(argv[++i])) * 1024 * 1024;
    } else if (a == "--start-unloaded") {
      eopts.start_unloaded = true;
    } else if (a == "--idle-unload" && i + 1 < argc) {
      scfg.idle_unload_seconds = std::stoi(argv[++i]);
    } else if (a == "--output-dir" && i + 1 < argc) {
      scfg.output_dir = argv[++i];
    } else if (a == "--list-devices") {
      const auto devs = qwedit::list_cuda_devices();
      if (devs.empty()) {
        std::printf("No CUDA devices detected.\n");
        return 1;
      }
      for (const auto& d : devs) {
        std::printf("GPU %d: %s (sm_%d%d) — %.1f / %.1f GiB free\n",
                    d.device_index, d.device_name.c_str(), d.sm_major, d.sm_minor,
                    d.free_bytes / (1024.0 * 1024.0 * 1024.0),
                    d.total_bytes / (1024.0 * 1024.0 * 1024.0));
      }
      return 0;
    } else if (a == "--help" || a == "-h") {
      std::printf(
          "Usage: qwedit-serve --model-dir <dir> [--host 127.0.0.1] [--port 8006]\n"
          "                    [--device 0] [--list-devices] [--max-vram-mib 5888]\n"
          "                    [--start-unloaded] [--idle-unload <sec>] [--output-dir outputs]\n");
      return 0;
    }
  }

  if (eopts.model_dir.empty()) {
    std::fprintf(stderr, "Error: --model-dir is required\n");
    return 1;
  }

  try {
    auto engine = qwedit::create_engine(eopts);
    qwedit::serve::HttpServer server(std::move(engine), scfg);
    g_server = &server;
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    return server.run();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Fatal: %s\n", e.what());
    return 1;
  }
}
