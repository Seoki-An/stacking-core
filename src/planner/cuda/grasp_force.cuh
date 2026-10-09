#pragma once
#include <cuda_runtime.h>

namespace stacking_core {
struct grasp_force_config_t;
}

namespace stacking_core::cuda_detail {
struct grasp_force_contact_t {
  // Row-major 3x6 map from the body wrench space to contact coordinates.
  float jac[18];
  // rho + k_comp gap^2, one entry for all three rows.
  float diag;
};
// One problem and wrench. Contacts are shared by a problem's wrench jobs;
// state rows belong to this job alone.
struct grasp_force_job_t {
  int contact_offset = 0, count = 0, state_offset = 0;
  float load[6] = {};
  int iters = 0, converged = 0;
};
struct grasp_force_params_t {
  float weight[6];
  float friction, eps, beta, beta_factor_max, tol_abs, tol_rel;
  int max_iters, interval;
};
// Throws std::invalid_argument unless config is a valid cone_admm setup.
[[nodiscard]] grasp_force_params_t pack_grasp_force_params(grasp_force_config_t const& config);
// Each state row is the lifted auxiliary [t1, t2, eps, n] and its dual.
void launch_grasp_force(grasp_force_job_t* jobs, int job_count,
                        grasp_force_contact_t const* contacts, float* state,
                        grasp_force_params_t params, cudaStream_t stream);
} // namespace stacking_core::cuda_detail
