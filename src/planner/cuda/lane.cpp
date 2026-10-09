#include "lane.hpp"
#include "../../cuda/packing.hpp"

#include <stacking_core/planner/grasp.hpp>

namespace stacking_core::cuda_detail {
grasp_solve_params_t pack_grasp_solve_params(grasp_generation_config_t const& config,
                                             int row_stride) {
  grasp_trust_region_config_t const& tr = config.trust_region;
  grasp_alm_config_t const& alm = config.alm;
  grasp_solve_params_t out;
  out.subproblem_tol = pack_scalar(tr.subproblem_tol);
  out.radius_init = pack_scalar(tr.radius_init);
  out.radius_max = pack_scalar(tr.radius_max);
  out.radius_reduction = pack_scalar(tr.radius_reduction);
  out.radius_expansion = pack_scalar(tr.radius_expansion);
  out.gain_ratio_lower = pack_scalar(tr.gain_ratio_lower);
  out.gain_ratio_upper = pack_scalar(tr.gain_ratio_upper);
  out.improvement_tol = pack_scalar(tr.improvement_tol);
  out.step_tol = pack_scalar(tr.step_tol);
  out.tr_max_iters = tr.max_iters;
  out.inequality_tol = pack_scalar(alm.inequality_tol);
  out.penalty_init = pack_scalar(alm.inequality_penalty_init);
  out.penalty_increase = pack_scalar(alm.inequality_penalty_increase);
  out.alm_max_iters = alm.max_iters;
  out.row_stride = row_stride;
  return out;
}

} // namespace stacking_core::cuda_detail
