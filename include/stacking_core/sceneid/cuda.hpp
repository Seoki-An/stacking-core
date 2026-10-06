#pragma once

#include <stacking_core/sceneid/types.hpp>

#include <span>
#include <memory>

namespace stacking_core {

// Holds the observation and body-frame surface samples on the GPU. Each
// evaluation uploads only poses, rebuilds a cutoff-sized spatial hash on the
// device, and returns exact nearest matches inside the outlier cutoff.
class SceneIdCudaScan {
public:
  SceneIdCudaScan(sceneid_problem_t const& problem,
                  sceneid_config_t const& config);
  ~SceneIdCudaScan();
  SceneIdCudaScan(SceneIdCudaScan&&) noexcept;
  SceneIdCudaScan& operator=(SceneIdCudaScan&&) noexcept;
  SceneIdCudaScan(SceneIdCudaScan const&) = delete;
  SceneIdCudaScan& operator=(SceneIdCudaScan const&) = delete;

  [[nodiscard]] sceneid_scan_evaluation_t evaluate(
    std::span<pose_t const> poses = {}) const;
  [[nodiscard]] sceneid_result_t solve() const;
  [[nodiscard]] std::size_t stone_count() const noexcept;

private:
  struct impl;
  std::unique_ptr<impl> impl_;
};

// One-shot convenience path. Repeated calls should reuse SceneIdCudaScan.
[[nodiscard]] sceneid_scan_evaluation_t evaluate_sceneid_scan_cuda(
  sceneid_problem_t const& problem,
  sceneid_config_t const& config,
  std::span<pose_t const> poses = {});

} // namespace stacking_core
