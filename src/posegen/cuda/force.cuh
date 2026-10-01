#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
namespace stacking_core::cuda_detail {
struct force_config_t {
  float wrench[36] = {}, rho = 0, k_comp = 0, eps = 0, gravity = 0;
  float tol_abs = 0, tol_rel = 0;
  int max_iters = 0, interval = 1;
};
struct force_job_t {
  force_config_t config;
  int bodies = 0, contacts = 0;
  // 0 active, 1 converged, 2 iteration limit, 3 numerical failure, 4 invalid.
  int status = 4, iters = 0, dirty = 1, beta_updates = 0, factorizations = 0;
  float beta_contact = 0, beta_consensus = 0, primal = 0, dual = 0;
  float c_feq = 0, c_comp = 0, c_reg = 0, cone_violation = 0;
};
struct force_body_t {
  int offset = 0, count = 0, boundary = 0, candidate = 0;
  float mass = 0, lu[36] = {}, wrench[6] = {};
  int piv[6] = {}, failed = 0;
  float dual = 0, scale = 0, c_feq = 0, c_comp = 0, c_reg = 0;
};
struct force_incidence_t {
  int body = 0, pair = 0;
  float jac[18] = {}, gap_sq = 0, base = 0, inv = 0;
  float force[3] = {}, consensus[3] = {}, auxiliary[4] = {}, contact_dual[4] = {};
  float rhs[3] = {}, q[3] = {};
};
struct force_contact_t {
  int first = 0, second = -1;
  float friction = 0, representative[3] = {}, multiplier = 0;
  float primal = 0, primal_scale = 0, dual_scale = 0, violation = 0;
  int failed = 0;
};
struct force_view_t {
  force_job_t *jobs;
  force_body_t *bodies;
  force_contact_t *contacts;
  force_incidence_t *incidences;
  std::size_t batch, body_capacity, contact_capacity, incidence_capacity;
};
void force_sweep(force_view_t view, cudaStream_t stream);
void force_finish(force_view_t view, cudaStream_t stream);
} // namespace stacking_core::cuda_detail
