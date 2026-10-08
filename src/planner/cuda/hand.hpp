#pragma once
#include <stacking_core/cuda/packed.hpp>

namespace stacking_core {
struct gripper_model_t;
}

namespace stacking_core::cuda_detail {
inline constexpr int grasp_hand_max_links = 16;
inline constexpr int grasp_hand_max_bodies = 16;

enum class grasp_joint_e : int { fixed, revolute, prismatic };

struct grasp_hand_link_t {
  // An earlier link, or -1 for the root.
  int parent = -1;
  grasp_joint_e type = grasp_joint_e::fixed;
  cuda_pose_t parent_from_child;
  float axis[3] = {};
  // The joint position is affine in the opening: position + rate * opening.
  float position = 0, rate = 0;
};

// The subtree of the gripper's root link, parents first.
struct grasp_hand_t {
  int link_count = 0, body_count = 0;
  cuda_pose_t grasp_from_root;
  float opening_upper = 0;
  grasp_hand_link_t links[grasp_hand_max_links];
  // The link of each collision body, in gripper.collision_bodies order.
  int body_links[grasp_hand_max_bodies] = {};
};

// Packs the subtree of the gripper's root link. Throws std::invalid_argument
// when root_link has a parent, a collision body lies outside the subtree, or
// the subtree has too many links or bodies.
[[nodiscard]] grasp_hand_t pack_grasp_hand(gripper_model_t const& gripper);

} // namespace stacking_core::cuda_detail
