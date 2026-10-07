#include "scene_state.hpp"

#include <stacking_core/collision/broad_phase.hpp>
#include <stacking_core/collision/middle_phase.hpp>
#include <stacking_core/collision/narrow_phase.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stacking_core::sceneid_detail {

contact_key_t contact_key(collision_pair_t const& pair) {
  return {pair.first.entity.value(), pair.first.geometry.value(),
          pair.second.entity.value(), pair.second.geometry.value()};
}

std::shared_ptr<SceneSnapshot const> posed_snapshot(
  sceneid_problem_t const& problem, std::span<pose_t const> poses,
  bool zero_stone_motion) {
  std::unordered_map<EntityId, std::size_t> stone_index;
  for (std::size_t i = 0; i < problem.stones.size(); ++i) {
    stone_index.emplace(problem.stones[i].entity, i);
  }
  SceneSnapshot const& source = problem.scene.snapshot();
  std::vector<BodyInstance> bodies;
  bodies.reserve(source.bodyCount());
  for (std::size_t i = 0; i < source.bodyCount(); ++i) {
    BodyInstance body = source.body(i);
    auto const iter = stone_index.find(body.id());
    if (iter != stone_index.end()) {
      body.setFrameFromBody(poses[iter->second]);
      if (zero_stone_motion) body.setMotion(motion_t {});
    }
    bodies.push_back(std::move(body));
  }
  return std::make_shared<SceneSnapshot>(scene_snapshot_config_t {
    .frame = source.frame(),
    .bodies = std::move(bodies),
  });
}

SceneView full_view(std::shared_ptr<SceneSnapshot const> snapshot) {
  std::vector<EntityId> ids;
  ids.reserve(snapshot->bodyCount());
  for (std::size_t i = 0; i < snapshot->bodyCount(); ++i) {
    ids.push_back(snapshot->body(i).id());
  }
  return SceneView {std::move(snapshot), std::move(ids)};
}

sceneid_gap_evaluation_t screen_gaps(
  SceneView const& full, Scalar tolerance,
  std::map<contact_key_t, contact_feature_t const*> const& known) {
  auto const body_pairs = bounding_volume_broad_phase(full, tolerance);
  auto const geometry_pairs = bounding_volume_middle_phase(
    full, body_pairs, tolerance);
  sceneid_gap_evaluation_t result;
  result.nonpenetrating = true;
  result.contacts.reserve(geometry_pairs.size());
  for (collision_pair_t const& pair : geometry_pairs) {
    auto const iter = known.find(contact_key(pair));
    contact_feature_t contact = iter != known.end() ?
      *iter->second : compute_contact(full.snapshot(), pair);
    if (!std::isfinite(contact.gap) || !contact.point_first.allFinite() ||
        !contact.point_second.allFinite() || !contact.normal.allFinite()) {
      throw std::runtime_error("sceneid contact query returned nonfinite data");
    }
    result.worst_gap = std::min(result.worst_gap, contact.gap);
    result.nonpenetrating &= contact.gap >= -tolerance;
    result.contacts.push_back(std::move(contact));
  }
  return result;
}

} // namespace stacking_core::sceneid_detail
