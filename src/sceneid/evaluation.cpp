#include <stacking_core/sceneid/evaluation.hpp>

#include "scan.hpp"
#include "scene_state.hpp"

#include <vector>

namespace stacking_core {

sceneid_gap_evaluation_t screen_sceneid_gaps(
  sceneid_problem_t const& problem,
  sceneid_config_t const& config,
  std::span<pose_t const> poses) {
  std::vector<pose_t> const resolved =
    sceneid_detail::validate_and_resolve_poses(problem, config, poses);

  // The full canonical snapshot includes colliders omitted from the view.
  return sceneid_detail::screen_gaps(
    sceneid_detail::full_view(sceneid_detail::posed_snapshot(problem, resolved)),
    config.penetration_tolerance);
}

sceneid_evaluation_t evaluate_sceneid(
  sceneid_problem_t const& problem,
  sceneid_config_t const& config,
  std::span<pose_t const> poses) {
  return sceneid_evaluation_t {
    .scan = evaluate_sceneid_scan(problem, config, poses),
    .gaps = screen_sceneid_gaps(problem, config, poses),
  };
}

} // namespace stacking_core
