#pragma once
#include "hand.hpp"

#include <cstdint>
#include <vector>

namespace stacking_core {
class KinematicState;
} // namespace stacking_core

namespace stacking_core::cuda_detail {
inline constexpr int robot_max_links = 32;
inline constexpr int robot_max_dof = 8;

struct robot_link_t {
  // An earlier link, or -1 for a root, whose pose is parent_from_child.
  int parent = -1;
  chain_joint_e type = chain_joint_e::fixed;
  cuda_pose_t parent_from_child;
  float axis[3] = {};
  // The joint position is offset + multiplier * q[dof]; dof is -1 for a
  // fixed joint.
  int dof = -1;
  float multiplier = 0, offset = 0;
};

// A kinematic model and its root poses, links ordered parents first.
struct robot_chain_t {
  int link_count = 0, dof = 0;
  robot_link_t links[robot_max_links];
};

// Packs a state's model and root poses. link_ids receives the model link of
// each chain link. Throws std::invalid_argument beyond the fixed sizes.
[[nodiscard]] robot_chain_t pack_robot_chain(KinematicState const& state,
                                             std::vector<std::uint64_t>& link_ids);

} // namespace stacking_core::cuda_detail
