#include "models/moss/scheduler.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qwedit::moss {

MossSchedule build_moss_schedule(std::int32_t num_inference_steps, float shift,
                                 float training_shift, std::int32_t num_train_timesteps) {
  if (num_inference_steps < 1 || shift <= 0.0f || training_shift <= 0.0f) {
    throw std::runtime_error("build_moss_schedule: invalid steps/shift");
  }

  auto make_grid = [&](std::int32_t count, float s) {
    std::vector<float> out(static_cast<std::size_t>(count));
    const double lower = static_cast<double>(s) / (num_train_timesteps + static_cast<double>(s) - 1.0);
    for (std::int32_t i = 0; i < count; ++i) {
      const double v = (count == 1)
                           ? 1.0
                           : (1.0 + (lower - 1.0) * static_cast<double>(i) / (count - 1));
      const double sv = static_cast<double>(s) * v / (1.0 + (static_cast<double>(s) - 1.0) * v);
      out[static_cast<std::size_t>(i)] = static_cast<float>(sv);
    }
    return out;
  };

  const auto raw_sigmas = make_grid(num_inference_steps, shift);
  auto training = make_grid(num_train_timesteps, training_shift);
  std::reverse(training.begin(), training.end());  // ascending

  std::vector<float> snapped;
  snapped.reserve(raw_sigmas.size());
  for (float s : raw_sigmas) {
    auto it = std::lower_bound(training.begin(), training.end(), s);
    std::size_t upper =
        (it == training.end()) ? (training.size() - 1) : static_cast<std::size_t>(it - training.begin());
    std::size_t lower = (upper > 0) ? (upper - 1) : 0;
    const float pick = (std::abs(s - training[lower]) <= std::abs(training[upper] - s))
                           ? training[lower]
                           : training[upper];
    if (snapped.empty() || snapped.back() != pick) {
      snapped.push_back(pick);
    }
  }

  MossSchedule sched;
  sched.timesteps.reserve(snapped.size());
  sched.sigmas.reserve(snapped.size() + 1);
  for (float s : snapped) {
    sched.sigmas.push_back(s);
    sched.timesteps.push_back(s * static_cast<float>(num_train_timesteps));
  }
  sched.sigmas.push_back(0.0f);
  return sched;
}

}  // namespace qwedit::moss
