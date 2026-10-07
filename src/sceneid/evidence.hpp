#pragma once

#include <stacking_core/sceneid/types.hpp>

#include <span>
#include <vector>

namespace stacking_core::sceneid_detail {

// Gauss-Newton information of the scan loss per stone, in the pose metric's
// scaled coordinates: scene translation over the length scale and body
// rotation.
[[nodiscard]] std::vector<Matrix6> scan_information(
  sceneid_problem_t const& problem, sceneid_config_t const& config,
  std::span<pose_t const> poses, sceneid_scan_evaluation_t const& scan);

[[nodiscard]] std::vector<sceneid_evidence_t> evaluate_sceneid_evidence(
  sceneid_problem_t const& problem, sceneid_config_t const& config,
  std::span<pose_t const> poses,
  sceneid_scan_evaluation_t const& scan);

} // namespace stacking_core::sceneid_detail
