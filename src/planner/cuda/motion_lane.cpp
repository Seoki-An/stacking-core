#include "motion_lane.hpp"
#include "../../cuda/packing.hpp"

#include <stacking_core/planner/motion.hpp>

namespace stacking_core::cuda_detail {
motion_solve_params_t pack_motion_solve_params(motion_planning_config_t const& config) {
  motion_solve_params_t out;
  out.step_size = pack_scalar(config.step_size);
  out.tol = pack_scalar(config.tol);
  out.alm_tol = pack_scalar(config.collision_alm_tol);
  out.beta_init = pack_scalar(config.collision_alm_beta_init > 0.0 ? config.collision_alm_beta_init
                                                                   : config.collision_weight);
  out.beta_increase = pack_scalar(config.collision_alm_beta_increase);
  out.max_iters = config.max_iters;
  out.alm_enabled = config.collision_alm_enabled;
  out.alm_max_iters = config.collision_alm_max_iters;
  return out;
}

} // namespace stacking_core::cuda_detail
