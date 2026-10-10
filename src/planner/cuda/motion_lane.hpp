#pragma once

namespace stacking_core {
struct motion_planning_config_t;
}

namespace stacking_core::cuda_detail {
// The line-search and ALM settings of motion_planning_config_t.
struct motion_solve_params_t {
  float step_size = 0, tol = 0, alm_tol = 0, beta_init = 0, beta_increase = 0;
  int max_iters = 0, alm_enabled = 0, alm_max_iters = 0;
};

[[nodiscard]] motion_solve_params_t pack_motion_solve_params(
    motion_planning_config_t const& config);

} // namespace stacking_core::cuda_detail
