#pragma once

#include <stacking_core/sceneid/types.hpp>

#include <span>

namespace stacking_core {

// Pose overrides, when supplied, are in problem.stones order. An empty span
// evaluates the poses in problem.scene. These functions do not optimize poses
// or return a scene for replanning.
[[nodiscard]] sceneid_scan_evaluation_t evaluate_sceneid_scan(
  sceneid_problem_t const& problem,
  sceneid_config_t const& config,
  std::span<pose_t const> poses = {});

[[nodiscard]] sceneid_gap_evaluation_t screen_sceneid_gaps(
  sceneid_problem_t const& problem,
  sceneid_config_t const& config,
  std::span<pose_t const> poses = {});

[[nodiscard]] sceneid_evaluation_t evaluate_sceneid(
  sceneid_problem_t const& problem,
  sceneid_config_t const& config,
  std::span<pose_t const> poses = {});

} // namespace stacking_core
