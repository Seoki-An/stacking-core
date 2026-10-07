#pragma once

#include <stacking_core/sceneid/types.hpp>

#include <span>
#include <functional>

namespace stacking_core {

using sceneid_scan_evaluator_t = std::function<sceneid_scan_evaluation_t(
  std::span<pose_t const>)>;

// Approximate ICP proximal solve in a fixed chart. The multiplier is a
// covector in the trivialized dual of scene translation and body rotation,
// and rho the consensus penalty. Physical poses and multiplier are in stones
// order.
[[nodiscard]] sceneid_icp_prox_result_t solve_sceneid_icp_proximal(
  sceneid_problem_t const& problem,
  sceneid_config_t const& config,
  std::span<pose_t const> chart_seed,
  std::span<pose_t const> physical_poses,
  std::span<Vector6 const> multiplier,
  Scalar rho,
  std::span<Vector6 const> initial);

[[nodiscard]] sceneid_icp_prox_result_t solve_sceneid_icp_proximal(
  sceneid_problem_t const& problem,
  sceneid_config_t const& config,
  std::span<pose_t const> chart_seed,
  std::span<pose_t const> physical_poses,
  std::span<Vector6 const> multiplier,
  Scalar rho,
  std::span<Vector6 const> initial,
  sceneid_scan_evaluator_t const& scan);

class SceneIdentifier {
public:
  explicit SceneIdentifier(sceneid_config_t config);
  [[nodiscard]] sceneid_result_t solve(sceneid_problem_t const& problem) const;
  [[nodiscard]] sceneid_result_t solve(
    sceneid_problem_t const& problem,
    sceneid_scan_evaluator_t const& scan) const;

private:
  sceneid_config_t config_;
};

} // namespace stacking_core
