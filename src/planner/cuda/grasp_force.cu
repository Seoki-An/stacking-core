#include "grasp_force.cuh"
#include <stdexcept>

namespace stacking_core::cuda_detail {
namespace {
constexpr unsigned full = 0xffffffffu;

__device__ float warp_sum(float value) {
  for (int offset = 16; offset > 0; offset /= 2)
    value += __shfl_xor_sync(full, value, offset);
  return value;
}

__device__ float warp_max(float value) {
  for (int offset = 16; offset > 0; offset /= 2)
    value = fmaxf(value, __shfl_xor_sync(full, value, offset));
  return value;
}

// Partial-pivot LU of a row-major 6x6 matrix; every lane factors the same
// matrix, so no broadcast is needed.
__device__ void factor6(float* a, int* piv) {
  for (int k = 0; k < 6; ++k) {
    int p = k;
    for (int i = k + 1; i < 6; ++i)
      if (fabsf(a[6 * i + k]) > fabsf(a[6 * p + k]))
        p = i;
    piv[k] = p;
    if (p != k)
      for (int j = 0; j < 6; ++j) {
        float const t = a[6 * k + j];
        a[6 * k + j] = a[6 * p + j];
        a[6 * p + j] = t;
      }
    for (int i = k + 1; i < 6; ++i) {
      a[6 * i + k] /= a[6 * k + k];
      for (int j = k + 1; j < 6; ++j)
        a[6 * i + j] -= a[6 * i + k] * a[6 * k + j];
    }
  }
}

__device__ void solve6(float const* lu, int const* piv, float* b) {
  for (int k = 0; k < 6; ++k) {
    float const t = b[k];
    b[k] = b[piv[k]];
    b[piv[k]] = t;
  }
  for (int i = 1; i < 6; ++i)
    for (int j = 0; j < i; ++j)
      b[i] -= lu[6 * i + j] * b[j];
  for (int i = 5; i >= 0; --i) {
    for (int j = i + 1; j < 6; ++j)
      b[i] -= lu[6 * i + j] * b[j];
    b[i] /= lu[6 * i + i];
  }
}

// Projection onto ||f[0:3]|| <= friction f[3], as in solve_contact_graph_admm.
__device__ void project_cone(float* f, float friction) {
  float const r = sqrtf(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
  float n = f[3];
  if (n < -friction * r) {
    f[0] = f[1] = f[2] = f[3] = 0.f;
    return;
  }
  if (r < friction * n)
    return;
  n = (friction * r + n) / (friction * friction + 1.f);
  float const scale = r > 0.f ? friction * n / r : 0.f;
  f[0] *= scale;
  f[1] *= scale;
  f[2] *= scale;
  f[3] = n;
}

// Butterfly reductions of several values at once, so their shuffles
// overlap; every lane receives the results.
template <int N> __device__ void warp_sum_all(float (&values)[N]) {
  for (int offset = 16; offset > 0; offset /= 2)
    for (int k = 0; k < N; ++k)
      values[k] += __shfl_xor_sync(0xffffffffu, values[k], offset);
}

// One warp per job and one lane per contact. The loop is the FP32 form of
// grasp_detail::solve_admm_forces: Woodbury force update, lifted cone
// projection, dual update, bounded residual-balanced beta, and its stopping
// test.
__global__ void grasp_force_kernel(grasp_force_job_t* jobs, int job_count,
                                   grasp_force_contact_t const* contacts,
                                   float* state, grasp_force_params_t p) {
  int const warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  int const lane = threadIdx.x & 31;
  if (warp >= job_count)
    return;
  grasp_force_job_t& job = jobs[warp];
  bool const active = lane < job.count;
  float jac[18] = {}, diag = 0.f, aux[4] = {}, dual[4] = {}, q[3] = {};
  float* row = state + 8 * (job.state_offset + lane);
  if (active) {
    grasp_force_contact_t const& contact = contacts[job.contact_offset + lane];
    for (int k = 0; k < 18; ++k)
      jac[k] = contact.jac[k];
    diag = contact.diag;
    for (int k = 0; k < 4; ++k) {
      aux[k] = row[k];
      dual[k] = row[4 + k];
    }
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 6; ++c)
        q[r] += jac[6 * r + c] * p.weight[c] * job.load[c];
  }

  float beta = p.beta, d_inv = 0.f, lu[36], previous[3] = {};
  int piv[6];
  bool dirty = true;
  int iters = 0;
  bool converged = false;
  // The residual-to-tolerance ratio at the last interval, and how many
  // intervals in a row it failed to improve: FP32 can stall above the
  // tolerance, and the launch would wait for max_iters.
  float checkpoint = INFINITY;
  int stalled = 0;
  for (int iter = 0; iter < p.max_iters; ++iter) {
    float rhs[3] = {beta * aux[0] - dual[0], beta * aux[1] - dual[1],
                    beta * aux[3] - dual[3]};
    if (dirty) {
      d_inv = active ? 1.f / (diag + beta) : 0.f;
      float sums[36];
      for (int a = 0; a < 6; ++a)
        for (int b = 0; b < 6; ++b) {
          float sum = 0.f;
          for (int r = 0; r < 3; ++r)
            sum += jac[6 * r + a] * d_inv * jac[6 * r + b];
          sums[6 * a + b] = sum;
        }
      warp_sum_all(sums);
      for (int a = 0; a < 6; ++a)
        for (int b = 0; b < 6; ++b)
          lu[6 * a + b] = p.weight[a] * sums[6 * a + b] + (a == b ? 1.f : 0.f);
      factor6(lu, piv);
    }
    for (int r = 0; r < 3; ++r)
      rhs[r] -= q[r];
    float y[6];
    for (int a = 0; a < 6; ++a) {
      float sum = 0.f;
      for (int r = 0; r < 3; ++r)
        sum += jac[6 * r + a] * d_inv * rhs[r];
      y[a] = sum;
    }
    warp_sum_all(y);
    for (int a = 0; a < 6; ++a)
      y[a] *= p.weight[a];
    solve6(lu, piv, y);
    float force[3];
    for (int r = 0; r < 3; ++r) {
      float sum = 0.f;
      for (int a = 0; a < 6; ++a)
        sum += jac[6 * r + a] * y[a];
      force[r] = active ? d_inv * rhs[r] - d_inv * sum : 0.f;
    }

    float dual_scale = 1e-3f, primal_scale = 1e-3f, dual_sq = 0.f;
    float local_scale = 0.f;
    for (int r = 0; r < 3; ++r) {
      float const residual = rhs[r] - beta * force[r];
      local_scale = fmaxf(local_scale, fmaxf(fabsf(residual), fabsf(q[r])));
      float const full_residual = residual + q[r] + dual[r == 2 ? 3 : r];
      dual_sq += active ? full_residual * full_residual : 0.f;
    }
    dual_scale = fmaxf(dual_scale, warp_max(local_scale));
    float const dual_res = sqrtf(warp_sum(dual_sq));

    float expanded[4] = {force[0], force[1], p.eps, force[2]};
    float primal = 0.f, local_primal_scale = 0.f, local_dual_scale = 0.f;
    if (active) {
      for (int k = 0; k < 4; ++k)
        aux[k] = expanded[k] + dual[k] / beta;
      project_cone(aux, p.friction);
      float sq = 0.f;
      for (int k = 0; k < 4; ++k) {
        float const gap = expanded[k] - aux[k];
        dual[k] += beta * gap;
        sq += gap * gap;
        local_primal_scale = fmaxf(local_primal_scale, fabsf(aux[k]));
        local_dual_scale = fmaxf(local_dual_scale, fabsf(dual[k]));
      }
      // Like the CPU, the primal residual also counts the force change.
      float change = 0.f;
      for (int r = 0; r < 3; ++r) {
        change += (force[r] - previous[r]) * (force[r] - previous[r]);
        previous[r] = force[r];
        local_primal_scale = fmaxf(local_primal_scale, fabsf(force[r]));
      }
      primal = sqrtf(sq) + sqrtf(change);
    }
    float const primal_res = warp_sum(primal);
    primal_scale = fmaxf(primal_scale, warp_max(local_primal_scale));
    dual_scale = fmaxf(dual_scale, warp_max(local_dual_scale));

    dirty = false;
    float const ratio_to_tol =
        fmaxf(primal_res / (p.tol_abs + p.tol_rel * primal_scale),
              dual_res / (p.tol_abs + p.tol_rel * dual_scale));
    if ((iter + 1) % p.interval == 0) {
      stalled = ratio_to_tol < 0.99f * checkpoint ? 0 : stalled + 1;
      checkpoint = fminf(checkpoint, ratio_to_tol);
    }
    if ((iter + 1) % p.interval == 0) {
      float const primal_ratio = primal_res / primal_scale;
      float const dual_ratio = dual_res / dual_scale;
      float const ratio = dual_ratio > 0.f ? sqrtf(primal_ratio / dual_ratio) : 1.f;
      if (isfinite(ratio) && ratio > 0.f) {
        beta *= fminf(fmaxf(ratio, 1.f / p.beta_factor_max), p.beta_factor_max);
        dirty = true;
      }
    }
    iters = iter + 1;
    if (primal_res < p.tol_abs + p.tol_rel * primal_scale &&
        dual_res < p.tol_abs + p.tol_rel * dual_scale) {
      converged = true;
      break;
    }
    if (stalled >= 3)
      break;
  }
  if (active)
    for (int k = 0; k < 4; ++k) {
      row[k] = aux[k];
      row[4 + k] = dual[k];
    }
  if (lane == 0) {
    job.iters = iters;
    job.converged = converged;
  }
}
} // namespace

void launch_grasp_force(grasp_force_job_t* jobs, int job_count,
                        grasp_force_contact_t const* contacts, float* state,
                        grasp_force_params_t params, cudaStream_t stream) {
  if (job_count == 0)
    return;
  int const warps_per_block = 4;
  grasp_force_kernel<<<(job_count + warps_per_block - 1) / warps_per_block,
                       32 * warps_per_block, 0, stream>>>(jobs, job_count, contacts,
                                                          state, params);
  if (cudaError_t error = cudaGetLastError(); error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace stacking_core::cuda_detail
