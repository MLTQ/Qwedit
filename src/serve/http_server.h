#pragma once

#include "qwedit/engine.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace qwedit::serve {

struct ServerConfig {
  std::string host = "127.0.0.1";
  int port = 8006;
  std::filesystem::path output_dir = "outputs";
  int idle_unload_seconds = 0;  // 0 = disabled (stay warm unless /v1/unload is called)
};

class HttpServer {
 public:
  HttpServer(std::unique_ptr<ImageEngine> engine, ServerConfig cfg);
  ~HttpServer();

  // Blocking listen loop. Returns 0 on clean shutdown.
  int run();
  void stop();

 private:
  void idle_watcher_loop();

  std::unique_ptr<ImageEngine> engine_;
  ServerConfig cfg_;

  std::mutex status_mu_;
  bool busy_ = false;
  ProgressEvent last_progress_;
  std::atomic<bool> cancel_requested_{false};
  std::atomic<bool> stopping_{false};
  std::chrono::steady_clock::time_point last_activity_;

  std::thread idle_thread_;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace qwedit::serve
