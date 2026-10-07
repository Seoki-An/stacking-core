#pragma once

#include <stacking_core/sceneid/types.hpp>

#include <span>

namespace stacking_core {

// The physical block uses the same fixed chart as the ICP block. The prior
// remains anchored to the input snapshot. The multiplier is a covector in
// the trivialized dual of scene translation and body rotation, and rho the
// consensus penalty. Only numerical DSF nonpenetration is a hard pose gate.
[[nodiscard]] sceneid_physical_prox_result_t solve_sceneid_physical_proximal(
  sceneid_problem_t const& problem,
  sceneid_config_t const& config,
  std::span<pose_t const> chart_seed,
  std::span<pose_t const> icp_poses,
  std::span<Vector6 const> multiplier,
  Scalar rho,
  std::span<Vector6 const> initial);

} // namespace stacking_core
