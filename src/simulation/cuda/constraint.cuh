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
  int dim = 3, projection_iters = 20;
  float projection_tol = 1e-5f, friction_ratio = .01f;
  // 0 active, 1 converged, 2 iteration limit, 3 stagnated, 4 numerical failure,
  // 5 rejected by packing. These are private device states.
  int status = 5, bodies = 0, contacts = 0, iters = 0, beta_updates = 0;
  float beta = 1, warm_beta = 0, scale_reference = 1, primal = 0, dual = 0;
  // A simulation timestep may solve across several launches. A pending job
  // resumes at iters with its stagnation state and skips the step setup.
  int pending = 0, last_improve = 0;
  float best = 0;
};
struct constraint_body_t {
  float mass[36] = {}, momentum[6] = {}, velocity[6] = {}, lower[36] = {};
  int offset = 0, count = 0;
};
// Adjacent contact threads read adjacent words. Tile boundaries also keep
// the transposed layout bounded for body-incidence gathers. Rows are separate
// arrays, so a Dim-row solve never touches the rows above Dim.
constexpr int max_contact_rows = 6;
struct constraint_contact_tile_t {
  int first[32] = {}, second[32] = {};
  float jac[2][6 * max_contact_rows][32] = {}, error[max_contact_rows][32] = {};
  float scale[32] = {}, friction[32] = {}, torsion[32] = {};
  // Patch semi-axes bounding the 6D tipping moments, in moment-row units.
  float semi_axis[2][32] = {};
  float impulse[max_contact_rows][32] = {};
  float auxiliary[2][max_contact_rows][32] = {};
};
struct constraint_contact_ref_t {
  constraint_contact_tile_t &tile;
  unsigned lane;
  int &first, &second;
  float &scale, &friction, &torsion;
  __host__ __device__ float &jac(int side, int a) const {
    return tile.jac[side][a][lane];
  }
  __host__ __device__ float &error(int r) const { return tile.error[r][lane]; }
  __host__ __device__ float &impulse(int r) const {
    return tile.impulse[r][lane];
  }
  __host__ __device__ float &auxiliary(int side, int r) const {
    return tile.auxiliary[side][r][lane];
  }
  __host__ __device__ float &semi_axis(int i) const {
    return tile.semi_axis[i][lane];
  }
};
__host__ __device__ inline constraint_contact_ref_t
contact_at(constraint_contact_tile_t *tiles, std::size_t k) {
  auto &tile = tiles[k / 32];
  unsigned lane = k % 32;
  return {tile,
          lane,
          tile.first[lane],
          tile.second[lane],
          tile.scale[lane],
          tile.friction[lane],
          tile.torsion[lane]};
}
struct constraint_view_t {
  constraint_job_t *jobs;
  constraint_body_t *bodies;
  constraint_contact_tile_t *contacts;
  int const *adjacency; // 2 * contact + side, in input contact order.
  std::size_t batch, body_capacity, contact_tiles, incidence_capacity;
  // Iterations per launch; zero solves every job to completion.
  int iteration_budget = 0;
};
void solve_constraints(constraint_view_t view, cudaStream_t stream,
                       int dim = 3);
} // namespace stacking_core::cuda_detail
