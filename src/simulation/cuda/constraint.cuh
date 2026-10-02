#pragma once
#include <cstddef>
#include <cuda_runtime.h>
namespace stacking_core::cuda_detail {
struct constraint_config_t {
  float tol_abs, tol_rel, beta_min, beta_max;
  float stagnation_tol, stagnation_min, stagnation_headroom, stagnation_max;
  int max_iters, beta_interval, stagnation_window;
};
struct constraint_job_t {
  constraint_config_t config{};
  // 0 active, 1 converged, 2 iteration limit, 3 stagnated, 4 numerical failure,
  // 5 rejected by packing. These are private device states.
  int status = 5, bodies = 0, contacts = 0, iters = 0, beta_updates = 0;
  float beta = 1, warm_beta = 0, scale_reference = 1, primal = 0, dual = 0;
};
struct constraint_body_t {
  float mass[36] = {}, momentum[6] = {}, velocity[6] = {}, lower[36] = {};
  int offset = 0, count = 0;
};
struct constraint_contact_t {
  int first = 0, second = -1;
  float jac[2][18] = {}, error[3] = {}, scale = 1, friction = 0;
  float impulse[3] = {}, auxiliary[2][3] = {};
};
struct constraint_view_t {
  constraint_job_t *jobs;
  constraint_body_t *bodies;
  constraint_contact_t *contacts;
  int const *adjacency; // 2 * contact + side, in input contact order.
  std::size_t batch, body_capacity, contact_capacity, incidence_capacity;
};
void solve_constraints(constraint_view_t view, cudaStream_t stream);
} // namespace stacking_core::cuda_detail
