#pragma once
#include "robot.hpp"

#include <stacking_core/cuda/queries.hpp>

#include <cstdint>
#include <optional>
#include <vector>

namespace stacking_core {
struct motion_robot_t;
struct motion_planning_config_t;
struct attachment_t;
class SceneView;
} // namespace stacking_core

namespace stacking_core::cuda_detail {
inline constexpr int motion_max_steps = 32;
inline constexpr int motion_max_moving = 8;

// The weights and margins of motion_planning_config_t.
struct motion_weights_t {
  float smooth = 0, boundary = 0, collision = 0, joint_limit = 0, smooth_boundary_alpha = 0,
        swing_smoothness_scale = 0, collision_margin = 0, joint_limit_margin = 0,
        grasped_boundary_pos_scale = 0, grasped_boundary_rot_scale = 0,
        collision_penetration_clamp = 0;
};

// A moving collision body: a chain link and the body's pose on it.
struct motion_moving_t {
  int link = 0;
  cuda_pose_t link_from_body;
};

// One geometry pair, in the order of add_collision_terms. second_moving is
// -1 for an obstacle. A target pair belongs to the carried body, which
// samples near either end skip.
struct motion_pair_t {
  int first_moving = 0, second_moving = -1, key = 0, target = 0;
  // Geometry indices in the first body's and the second body's models.
  int first_geometry = 0, second_geometry = 0;
  float feasibility_margin = 0;
};

// A body pair: its geometry pairs are pairs[begin, end).
struct motion_key_t {
  int begin = 0, end = 0;
  std::uint64_t first = 0, second = 0;
};

// The robot, weights and collision layout shared by the segments of one
// motion problem.
struct motion_layout_t {
  robot_chain_t chain;
  int moving_count = 0, tool_link = 0, grasped = 0;
  motion_moving_t moving[motion_max_moving];
  cuda_pose_t link_from_tool;
  float lower[robot_max_dof] = {}, upper[robot_max_dof] = {};
  int full_revolution[robot_max_dof] = {};
  motion_weights_t weights;
};

// A layout and the host-side pair and key tables of one scene. queries hold
// each pair's query with job 0; their bodies index the job view, whose
// moving bodies follow the scene bodies.
struct motion_problem_tables_t {
  motion_layout_t layout;
  std::vector<motion_pair_t> pairs;
  std::vector<motion_key_t> keys;
  std::vector<cuda_query_t> queries;
  // Scene view index of each moving body.
  std::vector<int> moving_view;
};

// Throws std::invalid_argument for geometry the device queries do not
// cover or beyond the fixed sizes.
[[nodiscard]] motion_problem_tables_t pack_motion_problem(
    SceneView const& scene, motion_robot_t const& robot,
    std::optional<attachment_t> const& attachment, motion_planning_config_t const& config);

} // namespace stacking_core::cuda_detail
