#pragma once
#include "robot.hpp"

namespace stacking_core {
struct grasp_generation_config_t;
struct joint_grasp_problem_t;
} // namespace stacking_core

namespace stacking_core::cuda_detail {
inline constexpr int joint_max_phases = 2;
// Phase-0 joints, the opening, then the joints of the second phase.
inline constexpr int joint_max_dim = joint_max_phases * robot_max_dof + 1;

// One joint-limit row pair of evaluate_joint: the joint position is
// offset + coefficient * q[index].
struct joint_limit_t {
  int index = 0;
  float coefficient = 0, offset = 0, lower = 0, upper = 0;
};

// The robot side of one joint grasp problem.
struct joint_problem_t {
  robot_chain_t chain;
  int grasp_link = 0, phases = 0, limit_count = 0;
  cuda_pose_t link_from_grasp;
  joint_limit_t limits[robot_max_dof];
  // ref_from_phase of the second phase's consistency rows.
  cuda_pose_t ref_from_phase;
};

// The trust-region and both ALM settings of solve_joint_grasp.
struct joint_solve_params_t {
  float subproblem_tol = 0, radius_init = 0, radius_max = 0, radius_reduction = 0,
        radius_expansion = 0, gain_ratio_lower = 0, gain_ratio_upper = 0,
        improvement_tol = 0, step_tol = 0;
  int tr_max_iters = 0;
  float inequality_tol = 0, equality_tol = 0, inequality_penalty_init = 0,
        inequality_penalty_increase = 0, equality_penalty_init = 0,
        equality_penalty_increase = 0;
  int alm_max_iters = 0;
};

struct joint_lane_outcome_t {
  float variables[joint_max_dim] = {};
  int total_iters = 0, alm_rounds = 0;
};

// Throws std::invalid_argument beyond the fixed sizes.
[[nodiscard]] joint_problem_t pack_joint_problem(joint_grasp_problem_t const& problem);

[[nodiscard]] joint_solve_params_t pack_joint_solve_params(
    grasp_generation_config_t const& config);

} // namespace stacking_core::cuda_detail
