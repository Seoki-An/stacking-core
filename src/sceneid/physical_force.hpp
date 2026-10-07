#pragma once

#include <stacking_core/sceneid/types.hpp>

#include "scene_state.hpp"

#include <array>
#include <map>
#include <span>
#include <vector>

namespace stacking_core::sceneid_detail {

// The graph ADMM state of one contact, in its copy order.
struct contact_warm_t {
  Vector3 force = Vector3::Zero();
  std::array<Vector3, 2> copy_force {Vector3::Zero(), Vector3::Zero()};
  std::array<Vector3, 2> consensus_dual {Vector3::Zero(), Vector3::Zero()};
  std::array<Vector4, 2> contact_dual {Vector4::Zero(), Vector4::Zero()};
  std::array<Vector4, 2> auxiliary {Vector4::Zero(), Vector4::Zero()};
};

using force_warm_t = std::map<contact_key_t, contact_warm_t>;

struct force_evaluation_t {
  bool converged = false;
  Scalar cost = 0.0;
  sceneid_gap_evaluation_t gaps;
  std::vector<diffable_contact_feature_t> features;
  std::vector<sceneid_force_contact_t> contacts;
  std::vector<Vector6> net_wrench;
  // Stones order: scene translation and right body rotation.
  std::vector<Vector6> grad;
  contact_force_stats_t stats;
  force_warm_t warm;
};

[[nodiscard]] force_evaluation_t evaluate_physical_force(
  sceneid_problem_t const& problem,
  sceneid_config_t const& config,
  std::span<pose_t const> poses,
  force_warm_t const& warm = {});

} // namespace stacking_core::sceneid_detail
