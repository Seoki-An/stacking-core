#pragma once

#include <stacking_core/sceneid/types.hpp>

#include <array>
#include <map>
#include <span>
#include <vector>

namespace stacking_core::sceneid_detail {

using contact_key_t = std::array<EntityId::value_type, 4>;
using force_warm_t = std::map<contact_key_t, Vector3>;

struct force_evaluation_t {
  bool converged = false;
  Scalar cost = 0.0;
  sceneid_gap_evaluation_t gaps;
  std::vector<diffable_contact_feature_t> features;
  std::vector<sceneid_force_contact_t> contacts;
  std::vector<Vector6> net_wrench;
  contact_force_stats_t stats;
  force_warm_t warm;
};

[[nodiscard]] force_evaluation_t evaluate_physical_force(
  sceneid_problem_t const& problem,
  sceneid_config_t const& config,
  std::span<pose_t const> poses,
  force_warm_t const& warm = {});

} // namespace stacking_core::sceneid_detail
