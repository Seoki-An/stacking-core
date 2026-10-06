#pragma once

#include <stacking_core/sceneid/types.hpp>

#include <span>

namespace stacking_core::sceneid_detail {

[[nodiscard]] std::vector<sceneid_evidence_t> evaluate_sceneid_evidence(
  sceneid_problem_t const& problem, sceneid_config_t const& config,
  std::span<pose_t const> poses,
  sceneid_scan_evaluation_t const& scan);

} // namespace stacking_core::sceneid_detail
