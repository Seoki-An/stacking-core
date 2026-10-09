#pragma once

namespace stacking_core {
struct grasp_generation_config_t;
}

namespace stacking_core::cuda_detail {
// The trust-region and ALM settings of solve_grasp_pose, and the row stride
// of the lane buffers.
struct grasp_solve_params_t {
  float subproblem_tol = 0, radius_init = 0, radius_max = 0, radius_reduction = 0,
        radius_expansion = 0, gain_ratio_lower = 0, gain_ratio_upper = 0,
        improvement_tol = 0, step_tol = 0;
  int tr_max_iters = 0;
  float inequality_tol = 0, penalty_init = 0, penalty_increase = 0;
  int alm_max_iters = 0;
  // At least the largest row count of any lane.
  int row_stride = 0;
};

[[nodiscard]] grasp_solve_params_t pack_grasp_solve_params(
    grasp_generation_config_t const& config, int row_stride);

} // namespace stacking_core::cuda_detail
