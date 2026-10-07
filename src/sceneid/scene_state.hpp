#pragma once

#include <stacking_core/sceneid/types.hpp>

#include <array>
#include <map>
#include <memory>
#include <span>

namespace stacking_core::sceneid_detail {

using contact_key_t = std::array<EntityId::value_type, 4>;

[[nodiscard]] contact_key_t contact_key(collision_pair_t const& pair);

[[nodiscard]] std::shared_ptr<SceneSnapshot const> posed_snapshot(
  sceneid_problem_t const& problem, std::span<pose_t const> poses,
  bool zero_stone_motion = false);

// Every body of a snapshot, including colliders omitted from the solve view.
[[nodiscard]] SceneView full_view(std::shared_ptr<SceneSnapshot const> snapshot);

// Screens the geometry pairs within the tolerance. Contacts the caller has
// already computed for a pair are reused instead of queried again.
[[nodiscard]] sceneid_gap_evaluation_t screen_gaps(
  SceneView const& full, Scalar tolerance,
  std::map<contact_key_t, contact_feature_t const*> const& known = {});

} // namespace stacking_core::sceneid_detail
