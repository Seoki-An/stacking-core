#pragma once
#include "../../cuda/math.cuh"
#include "assembly.cuh"
#include "lane.hpp"

namespace stacking_core::cuda_detail {
// The value part of one evaluation; its rows are stored apart.
struct grasp_value_t {
  float objective = 0, score = 0;
  mat_t<7> grad;
};

// The FP32 counterpart of grasp_detail::grasp_lane_t. solve_grasp_pose has
// one identically zero equality row, so only the inequality ALM is kept.
struct grasp_lane_state_t {
  // Inequality rows per evaluation; only the leading obstacle rows may be
  // culled. Set before start and kept.
  int row_count = 0, obstacle_rows = 0;
  cuda_pose_t frame_from_grasp;
  float opening = 0;
  // The pending trial and the step that produced it.
  cuda_pose_t trial_frame_from_grasp;
  float trial_opening = 0;
  mat_t<7> step;
  int boundary = 0;
  // Buffer (0 or 1) of the accepted evaluation; the other receives trials.
  int accepted = 0, accepted_finite = 0;
  float beta = 0, prev_ineq = 0;
  int alm_iter = 0, alm_rounds = 0, iter = 0, total_iters = 0;
  float radius = 0;
  mat_t<7, 7> hess;
  // Margin with which trials of this ALM round are evaluated.
  float cull_margin = 0;
  float current_objective = 0;
  mat_t<7> current_grad;
  int done = 0;
};

// A batch of lanes. Lane l owns values[2 l + b] and the rows
// rows[(2 l + b) row_stride, ...) of buffer b, and the duals
// duals[l row_stride, ...).
struct grasp_lanes_t {
  grasp_lane_state_t* lanes = nullptr;
  grasp_value_t* values = nullptr;
  grasp_row_t* rows = nullptr;
  float* duals = nullptr;
  int count = 0;
};

// Each launch runs one warp per lane and skips finished lanes.
// start: from the grasp and the seed evaluation in buffer 0, as
//   start_grasp_lane. A non-finite seed finishes the lane at once; the CPU
//   solve throws on its first proposal instead.
// propose: propose_grasp_step, writing the trial grasp.
// advance: advance_grasp_lane with the trial evaluation in the other buffer.
//   A non-finite accepted evaluation finishes the lane, as above.
void launch_grasp_start(grasp_lanes_t lanes, grasp_solve_params_t params,
                        cudaStream_t stream);
void launch_grasp_propose(grasp_lanes_t lanes, grasp_solve_params_t params,
                          cudaStream_t stream);
void launch_grasp_advance(grasp_lanes_t lanes, grasp_solve_params_t params,
                          cudaStream_t stream);
} // namespace stacking_core::cuda_detail
