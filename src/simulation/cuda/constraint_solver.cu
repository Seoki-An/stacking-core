#include "constraint.cuh"
#include "contact.cuh"
#include <cfloat>
#include <cmath>
#include <cub/block/block_reduce.cuh>
#include <math_constants.h>

namespace stacking_core::cuda_detail {
namespace {
constexpr int threads = 256;
constexpr int warps = threads / 32;
struct metrics_t {
  float primal = 0, primal_scale = 0, dual = 0, dual_scale = 0;
};
struct max_metrics_t {
  __device__ metrics_t operator()(metrics_t a, metrics_t b) const {
    return {fmaxf(a.primal, b.primal), fmaxf(a.primal_scale, b.primal_scale),
            fmaxf(a.dual, b.dual), fmaxf(a.dual_scale, b.dual_scale)};
  }
};
// A warp owns each body's factor/RHS. Dynamically indexed triangular work is
// in shared memory, not a per-thread 36-element local array.
template <int Dim>
__device__ void
factorize(constraint_body_t &b, constraint_contact_tile_t *contacts,
          int const *adjacency, float beta, float *matrix, int *failed) {
  unsigned lane = threadIdx.x & 31;
  for (int k = lane; k < 36; k += 32) {
    int r = k / 6, col = k % 6;
    float value = b.mass[k];
    for (int i = 0; i < b.count; ++i) {
      int ref = adjacency[b.offset + i];
      auto c = contact_at(contacts, ref / 2);
      float sum = 0;
      for (int a = 0; a < Dim; ++a)
        sum += c.jac(ref % 2, 6 * a + r) * c.jac(ref % 2, 6 * a + col);
      value += beta * sum;
    }
    matrix[k] = value;
  }
  __syncwarp();
  if (lane == 0) {
    for (int col = 0; col < 6; ++col) {
      for (int r = col; r < 6; ++r) {
        float value = matrix[6 * r + col];
        for (int k = 0; k < col; ++k)
          value -= matrix[6 * r + k] * matrix[6 * col + k];
        if (r == col) {
          if (!(value > 0) || !isfinite(value)) {
            atomicExch(failed, 1);
            value = 1;
          }
          matrix[6 * r + col] = sqrtf(value);
        } else {
          matrix[6 * r + col] = value / matrix[6 * col + col];
        }
      }
    }
  }
  __syncwarp();
  for (int k = lane; k < 36; k += 32)
    b.lower[k] = matrix[k];
  __syncwarp();
}
// Keep the three-row dot product and incidence summation order unchanged.
template <int Dim>
__device__ float rhs_term(constraint_contact_ref_t c, int side, int a) {
  float sum = 0;
  for (int r = 0; r < Dim; ++r)
    sum += c.jac(side, 6 * r + a) * (c.auxiliary(side, r) + 2 * c.impulse(r));
  return sum;
}
template <int Dim>
__device__ void velocity(constraint_body_t &b,
                         constraint_contact_tile_t *contacts,
                         int const *adjacency, float *rhs, int *failed) {
  unsigned lane = threadIdx.x & 31;
  float value = lane < 6 ? b.momentum[lane] : 0;
  if (b.count <= 4) {
    if (lane < 6)
      for (int i = 0; i < b.count; ++i) {
        int ref = adjacency[b.offset + i];
        value += rhs_term<Dim>(contact_at(contacts, ref / 2), ref % 2, lane);
      }
  } else {
    // Four groups of eight lanes evaluate four incidences concurrently.
    // The first six lanes then accumulate them in the original input order.
    unsigned component = lane % 8, slot = lane / 8;
    for (int i = 0; i < b.count; i += 4) {
      float sum = 0;
      if (component < 6 && i + slot < b.count) {
        int ref = adjacency[b.offset + i + slot];
        sum = rhs_term<Dim>(contact_at(contacts, ref / 2), ref % 2, component);
      }
      for (int group = 0; group < 4; ++group) {
        float term = __shfl_sync(0xffffffff, sum, group * 8 + component);
        if (lane < 6 && i + group < b.count)
          value += term;
      }
    }
  }
  if (lane < 6)
    rhs[lane] = value;
  __syncwarp();
  if (lane == 0) {
    // The factor and solution stay in registers (fully unrolled, constant
    // indices). The operations and their order match the shared-memory solve.
    float lower[6][6], x[6];
#pragma unroll
    for (int r = 0; r < 6; ++r) {
#pragma unroll
      for (int k = 0; k <= r; ++k)
        lower[r][k] = b.lower[6 * r + k];
      x[r] = rhs[r];
    }
#pragma unroll
    for (int r = 0; r < 6; ++r) {
      float value = x[r];
#pragma unroll
      for (int k = 0; k < r; ++k)
        value -= lower[r][k] * x[k];
      x[r] = value / lower[r][r];
    }
#pragma unroll
    for (int r = 5; r >= 0; --r) {
      float value = x[r];
#pragma unroll
      for (int k = r + 1; k < 6; ++k)
        value -= lower[k][r] * x[k];
      x[r] = value / lower[r][r];
    }
#pragma unroll
    for (int r = 0; r < 6; ++r)
      rhs[r] = x[r];
  }
  __syncwarp();
  if (lane < 6) {
    b.velocity[lane] = rhs[lane];
    if (!isfinite(rhs[lane]))
      atomicExch(failed, 1);
  }
  __syncwarp();
}
template <int Dim> __global__ void solve(constraint_view_t v) {
  auto &job = v.jobs[blockIdx.x];
  if (job.status || job.dim != Dim)
    return;
  auto *bodies = v.bodies + blockIdx.x * v.body_capacity;
  auto *contacts = v.contacts + blockIdx.x * v.contact_tiles;
  auto *adjacency = v.adjacency + blockIdx.x * v.incidence_capacity;
  using Reduce = cub::BlockReduce<metrics_t, threads>;
  __shared__ typename Reduce::TempStorage scratch;
  __shared__ float matrix[warps][36], rhs[warps][6];
  __shared__ int failed;
  unsigned lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  if (threadIdx.x == 0)
    failed = 0;
  __syncthreads();
  for (int k = threadIdx.x; k < job.contacts; k += blockDim.x) {
    auto c = contact_at(contacts, k);
    int sides = c.second < 0 ? 1 : 2;
    float scale = 0;
    for (int r = 0; r < Dim; ++r) {
      float sum = 0;
      for (int side = 0; side < sides; ++side) {
        float norm = 0;
        for (int a = 0; a < 6; ++a)
          norm += c.jac(side, 6 * r + a) * c.jac(side, 6 * r + a);
        sum += norm / job.scale_reference;
      }
      scale += 1.f / sqrtf(sum);
    }
    c.scale = scale / Dim;
    if (!(c.scale > 0) || !isfinite(c.scale))
      atomicExch(&failed, 1);
    for (int side = 0; side < sides; ++side) {
      for (int a = 0; a < 6 * Dim; ++a)
        c.jac(side, a) *= c.scale;
      if (job.warm_beta > 0 && job.beta != job.warm_beta)
        for (int r = 0; r < Dim; ++r)
          c.auxiliary(side, r) = (job.beta / job.warm_beta) *
                                     (c.auxiliary(side, r) + c.impulse(r)) -
                                 c.impulse(r);
    }
  }
  __syncthreads();
  for (int n = warp; n < job.bodies; n += warps) {
    factorize<Dim>(bodies[n], contacts, adjacency, job.beta, matrix[warp],
                   &failed);
    if (!bodies[n].count)
      velocity<Dim>(bodies[n], contacts, adjacency, rhs[warp],
                    &failed);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    if (failed)
      job.status = 4;
    else if (!job.contacts)
      job.status = 1;
  }
  __syncthreads();
  if (job.status)
    return;
  float best = CUDART_INF_F;
  int last_improve = 0;
  for (int iter = 0; iter < job.config.max_iters; ++iter) {
    metrics_t metric;
    // Projection precedes the velocity update, matching CPU SubADMM.
    for (int k = threadIdx.x; k < job.contacts; k += blockDim.x) {
      auto c = contact_at(contacts, k);
      float next[Dim];
      int sides = c.second < 0 ? 1 : 2;
      for (int r = 0; r < Dim; ++r) {
        float value = -job.beta * (c.scale * c.error(r));
        for (int side = 0; side < sides; ++side)
          value -= c.auxiliary(side, r);
        next[r] = value / sides;
        if (!isfinite(next[r]))
          atomicExch(&failed, 1);
      }
      if constexpr (Dim == 6) {
        project_limit_6d(next, c.friction, c.torsion, c.semi_axis(0),
                         c.semi_axis(1), job.projection_iters,
                         job.projection_tol, job.friction_ratio);
      } else if constexpr (Dim == 4) {
        project_limit(next, c.friction, c.torsion, job.projection_iters,
                      job.projection_tol, job.friction_ratio);
      } else {
        // Radial Coulomb projection: preserve positive normal, clamp tangents.
        if (next[2] <= 0)
          next[0] = next[1] = next[2] = 0;
        else {
          float tangent = hypotf(next[0], next[1]);
          if (!isfinite(tangent))
            atomicExch(&failed, 1);
          float limit = c.friction * next[2];
          if (tangent > limit) {
            next[0] = limit * next[0] / tangent;
            next[1] = limit * next[1] / tangent;
          }
        }
      }
      for (int r = 0; r < Dim; ++r) {
        float residual = ((c.impulse(r) - next[r]) / job.beta) / c.scale;
        if (!isfinite(next[r]) || !isfinite(c.scale * next[r]) ||
            !isfinite(residual))
          atomicExch(&failed, 1);
        metric.primal = fmaxf(metric.primal, fabsf(residual));
        metric.primal_scale = fmaxf(metric.primal_scale, fabsf(c.error(r)));
        c.impulse(r) = next[r];
      }
    }
    __syncthreads();
    for (int n = warp; n < job.bodies; n += warps)
      if (bodies[n].count)
        velocity<Dim>(bodies[n], contacts, adjacency, rhs[warp],
                      &failed);
    __syncthreads();
    for (int k = threadIdx.x; k < job.contacts; k += blockDim.x) {
      auto c = contact_at(contacts, k);
      for (int side = 0; side < (c.second < 0 ? 1 : 2); ++side) {
        auto const &b = bodies[side ? c.second : c.first];
        for (int r = 0; r < Dim; ++r) {
          float jv = 0;
          for (int a = 0; a < 6; ++a)
            jv += c.jac(side, 6 * r + a) * b.velocity[a];
          c.auxiliary(side, r) = job.beta * jv - c.impulse(r);
          float physical = jv / c.scale;
          if (!isfinite(physical) || !isfinite(c.auxiliary(side, r)))
            atomicExch(&failed, 1);
          metric.primal_scale = fmaxf(metric.primal_scale, fabsf(physical));
        }
      }
    }
    // Per-body gathers avoid floating-point atomic scatters and preserve the
    // ordered momentum sum. Auxiliaries above are not read by this phase.
    for (int n = warp; n < job.bodies; n += warps) {
      auto const &b = bodies[n];
      float mv = 0;
      if (lane < 6 && b.count)
        for (int a = 0; a < 6; ++a)
          mv += b.mass[6 * lane + a] * b.velocity[a];
      float residual = lane < 6 ? mv - b.momentum[lane] : 0;
      if (b.count <= 4) {
        if (lane < 6)
          for (int i = 0; i < b.count; ++i) {
            int ref = adjacency[b.offset + i];
            auto c = contact_at(contacts, ref / 2);
            float jt = 0;
            for (int r = 0; r < Dim; ++r)
              jt += c.jac(ref % 2, 6 * r + lane) * c.impulse(r);
            residual -= jt;
          }
      } else {
        unsigned component = lane % 8, slot = lane / 8;
        for (int i = 0; i < b.count; i += 4) {
          float jt = 0;
          if (component < 6 && i + slot < b.count) {
            int ref = adjacency[b.offset + i + slot];
            auto c = contact_at(contacts, ref / 2);
            for (int r = 0; r < Dim; ++r)
              jt += c.jac(ref % 2, 6 * r + component) * c.impulse(r);
          }
          for (int group = 0; group < 4; ++group) {
            float term = __shfl_sync(0xffffffff, jt, group * 8 + component);
            if (lane < 6 && i + group < b.count)
              residual -= term;
          }
        }
      }
      if (lane < 6 && b.count) {
        if (!isfinite(residual))
          atomicExch(&failed, 1);
        metric.dual = fmaxf(metric.dual, fabsf(residual));
        metric.dual_scale = fmaxf(
            metric.dual_scale,
            fmaxf(fabsf(mv), fmaxf(fabsf(b.momentum[lane]),
                                   fabsf(mv - b.momentum[lane] - residual))));
      }
    }
    float previous_beta = job.beta;
    // BlockReduce's internal barrier already orders every thread's reads of
    // job.beta and failed before thread 0 updates them; the barrier below
    // publishes the status and allows the next reduction to reuse scratch.
    auto total = Reduce(scratch).Reduce(metric, max_metrics_t{});
    if (threadIdx.x == 0) {
      job.iters = iter + 1;
      job.primal = total.primal;
      job.dual = total.dual;
      float ptol = job.config.tol_abs + job.config.tol_rel * total.primal_scale;
      float dtol = job.config.tol_abs + job.config.tol_rel * total.dual_scale;
      if (failed)
        job.status = 4;
      else if (iter > 0 && total.primal < ptol && total.dual < dtol)
        job.status = 1;
      else if (job.config.stagnation_window > 0) {
        float value = fmaxf(total.primal / ptol, total.dual / dtol);
        if (value < best * (1 - job.config.stagnation_tol)) {
          best = value;
          last_improve = iter;
        } else if (iter - last_improve >= job.config.stagnation_window &&
                   value > job.config.stagnation_min &&
                   value <= job.config.stagnation_headroom * best &&
                   value <= job.config.stagnation_max)
          job.status = 3;
      }
      if (!job.status && iter + 1 == job.config.max_iters)
        job.status = 2;
      if (!job.status && (iter + 1) % job.config.beta_interval == 0) {
        float pr =
            total.primal_scale > 0 ? total.primal / total.primal_scale : 0;
        float dr = total.dual_scale > 0 ? total.dual / total.dual_scale : 0;
        float candidate = dr > 0 ? sqrtf(pr / dr) : 1;
        if (isfinite(candidate) && candidate > 0) {
          job.beta = fminf(job.config.beta_max,
                           fmaxf(job.config.beta_min, job.beta * candidate));
          job.beta_updates += job.beta != previous_beta;
        }
      }
    }
    __syncthreads();
    if (job.status)
      return;
    if (job.beta != previous_beta) {
      for (int k = threadIdx.x; k < job.contacts; k += blockDim.x) {
        auto c = contact_at(contacts, k);
        for (int side = 0; side < (c.second < 0 ? 1 : 2); ++side)
          for (int r = 0; r < Dim; ++r)
            c.auxiliary(side, r) = (job.beta / previous_beta) *
                                       (c.auxiliary(side, r) + c.impulse(r)) -
                                   c.impulse(r);
      }
      __syncthreads();
      for (int n = warp; n < job.bodies; n += warps)
        if (bodies[n].count)
          factorize<Dim>(bodies[n], contacts, adjacency, job.beta, matrix[warp],
                         &failed);
      __syncthreads();
    }
  }
}
} // namespace
void solve_constraints(constraint_view_t view, cudaStream_t stream, int dim) {
  if (view.batch) {
    if (dim == 0 || dim == 3)
      solve<3><<<view.batch, threads, 0, stream>>>(view);
    if (dim == 0 || dim == 4)
      solve<4><<<view.batch, threads, 0, stream>>>(view);
    if (dim == 0 || dim == 6)
      solve<6><<<view.batch, threads, 0, stream>>>(view);
  }
}
} // namespace stacking_core::cuda_detail
