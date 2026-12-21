#pragma once

#include <cstdint>
#include <vector>

namespace qwedit::moss {

// Exact implementation of MOSSImageScheduler (pipeline_moss_image.py lines 264-288).
struct MossSchedule {
  std::vector<float> sigmas;     // length = steps + 1, ends with 0.0f
  std::vector<float> timesteps;  // length = steps, each = sigmas[i] * num_train_timesteps
};

MossSchedule build_moss_schedule(std::int32_t num_inference_steps, float shift = 5.0f,
                                 float training_shift = 1.0f,
                                 std::int32_t num_train_timesteps = 1000);

}  // namespace qwedit::moss
