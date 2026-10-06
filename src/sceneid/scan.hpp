#pragma once

#include <stacking_core/sceneid/types.hpp>

#include <span>
#include <vector>

namespace stacking_core::sceneid_detail {

struct sample_t {
  Vector3 point;
  std::size_t stone_index;
  std::size_t sample_index;
};

struct nearest_t {
  std::size_t sample_index;
  Scalar squared_distance;
};

[[nodiscard]] std::vector<pose_t> validate_and_resolve_poses(
  sceneid_problem_t const& problem,
  sceneid_config_t const& config,
  std::span<pose_t const> poses);

[[nodiscard]] std::vector<sample_t> prepare_samples(
  sceneid_problem_t const& problem,
  std::span<pose_t const> poses);

[[nodiscard]] sceneid_scan_evaluation_t reduce_scan_matches(
  sceneid_problem_t const& problem,
  sceneid_config_t const& config,
  std::span<sample_t const> samples,
  std::span<nearest_t const> nearest);

} // namespace stacking_core::sceneid_detail
