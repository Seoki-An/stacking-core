#pragma once
#include "joint.hpp"
#include "lane.cuh"
#include "robot.cuh"

namespace stacking_core::cuda_detail {
// The FP32 counterpart of solve_joint_grasp for one problem. Its pose-space
// evaluation runs through a grasp lane: the joint lane writes the trial's
// phase-0 grasp into the grasp lane, whose kinematics, culling, queries,
// assembly and force fill the grasp lane's trial buffer with 7-D rows. The
// joint lane maps them through the grasp map and adds the joint-limit and
// consistency rows; it never runs the grasp lane's own step.
struct joint_lane_state_t {
  // Accepted variables, the pending trial and the step that produced it.
  float x[joint_max_dim] = {}, trial[joint_max_dim] = {}, step[joint_max_dim] = {};
  int boundary = 0;
  float current_objective = 0, predicted = 0;
  // Buffer (0 or 1) of the accepted evaluation, as in the grasp lane.
  int accepted = 0, accepted_finite = 0;
  // Per buffer: the phase-0 grasp pose Jacobian and the second phase's two
  // consistency rows with their Jacobians in all variables.
  robot_jacobian_t grasp_jac[2];
  float eq[2][2] = {};
  float eq_jac[2][2][joint_max_dim] = {};
  // Duals of the joint-limit rows (upper then lower per phase) and of the
  // consistency rows; the 7-D rows keep theirs in the grasp lane duals.
  float limit_duals[2 * joint_max_phases * robot_max_dof] = {};
  float eq_duals[2] = {};
  float beta_ineq = 0, beta_eq = 0, prev_ineq = 0, prev_eq = 0;
  int alm_iter = 0, alm_rounds = 0, iter = 0, total_iters = 0;
  float radius = 0;
  int done = 0;
};

struct joint_lanes_t {
  joint_lane_state_t* lanes = nullptr;
  joint_problem_t const* problems = nullptr;
  int const* lane_problem = nullptr;
  grasp_lanes_t pose;
  int row_stride = 0;
  int count = 0;
};

// Each launch runs one warp per lane and skips finished lanes.
// init: the starting variables, and their grasp in the grasp lane so that
//   the next evaluation fills buffer 0.
// start: from the evaluation in buffer 0, as solve_joint_grasp's first
//   round.
// propose: one trust-region step and its trial grasp.
// advance: accept or reject the trial evaluation, and end the round.
void launch_joint_init(joint_lanes_t lanes, float const* variables, cudaStream_t stream);
void launch_joint_start(joint_lanes_t lanes, joint_solve_params_t params, cudaStream_t stream);
void launch_joint_propose(joint_lanes_t lanes, joint_solve_params_t params,
                          cudaStream_t stream);
void launch_joint_advance(joint_lanes_t lanes, joint_solve_params_t params,
                          cudaStream_t stream);
} // namespace stacking_core::cuda_detail
