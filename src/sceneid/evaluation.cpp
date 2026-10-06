#include <stacking_core/sceneid/evaluation.hpp>

#include "scan.hpp"
#include "scene_state.hpp"

#include <stacking_core/collision/broad_phase.hpp>
#include <stacking_core/collision/middle_phase.hpp>
#include <stacking_core/collision/narrow_phase.hpp>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace stacking_core {

sceneid_gap_evaluation_t screen_sceneid_gaps(
  sceneid_problem_t const& problem,
  sceneid_config_t const& config,
  std::span<pose_t const> poses) {
  std::vector<pose_t> const resolved =
    sceneid_detail::validate_and_resolve_poses(problem, config, poses);

  // The full canonical snapshot includes colliders omitted from the view.
  auto snapshot = sceneid_detail::posed_snapshot(problem, resolved);
  std::vector<EntityId> ids;
  ids.reserve(snapshot->bodyCount());
  for (std::size_t i = 0; i < snapshot->bodyCount(); ++i) {
    ids.push_back(snapshot->body(i).id());
  }
  SceneView full {snapshot, std::move(ids)};
  auto body_pairs = bounding_volume_broad_phase(
    full, config.penetration_tolerance);
  auto geometry_pairs = bounding_volume_middle_phase(
    full, body_pairs, config.penetration_tolerance);

  sceneid_gap_evaluation_t result;
  result.nonpenetrating = true;
  result.contacts.reserve(geometry_pairs.size());
  for (collision_pair_t const& pair : geometry_pairs) {
    contact_feature_t contact = compute_contact(*snapshot, pair);
    if (!std::isfinite(contact.gap) || !contact.point_first.allFinite() ||
        !contact.point_second.allFinite() || !contact.normal.allFinite()) {
      throw std::runtime_error("sceneid contact query returned nonfinite data");
    }
    result.worst_gap = std::min(result.worst_gap, contact.gap);
    result.nonpenetrating &=
      contact.gap >= -config.penetration_tolerance;
    result.contacts.push_back(std::move(contact));
  }
  return result;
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
