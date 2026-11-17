#include "force.cuh"
#include <cmath>

namespace stacking_core::cuda_detail {
namespace {
constexpr unsigned mask = 0xffffffffu;
__device__ float sum(float x) {
  for (int d = 16; d; d >>= 1)
    x += __shfl_down_sync(mask, x, d);
  return __shfl_sync(mask, x, 0);
}
__device__ float maximum(float x) {
  for (int d = 16; d; d >>= 1)
    x = fmaxf(x, __shfl_down_sync(mask, x, d));
  return __shfl_sync(mask, x, 0);
}
__device__ __forceinline__ void prepare_contact(force_view_t v, unsigned j, int c) {
  auto &job = v.jobs[j];
  if (job.status || c >= job.contacts)
    return;
  auto e = v.contacts[j * v.contact_capacity + c];
  auto inc = v.incidences + j * v.incidence_capacity;
  auto a = inc[e.first];
  float rep[3];
  for (int k = 0; k < 3; ++k) {
    rep[k] = a.force[k];
    if (e.second >= 0) {
      auto const &b = inc[e.second];
      rep[k] = .5f * (a.force[k] + a.consensus[k] / job.beta_consensus + b.force[k] +
                      b.consensus[k] / job.beta_consensus);
    }
    e.representative[k] = rep[k];
  }
  for (int side = 0; side < (e.second < 0 ? 1 : 2); ++side) {
    auto x = inc[side ? e.second : e.first];
    auto const &body = v.bodies[j * v.body_capacity + x.body];
    float penalty = job.beta_contact + (x.pair ? job.beta_consensus : 0);
    if (job.dirty)
      x.inv = 1 / (x.base + penalty);
    for (int k = 0; k < 3; ++k) {
      // Geometry, mass and wrench weights stay fixed throughout this solve.
      // New force jobs reset iters, including when reusing scene slots.
      float q;
      if (job.iters == 0) {
        q = 0;
        if (!body.boundary) {
          for (int t = 0; t < 6; ++t)
            q -= x.jac[6 * k + t] * job.config.wrench[6 * t + 2] * body.mass * job.config.gravity;
          for (int t = 0; t < 6; ++t)
            for (int u = 0; u < 6; ++u)
              q += x.jac[6 * k + t] * job.config.wrench[6 * t + u] * body.load[u];
        }
        x.q[k] = q;
      } else {
        q = x.q[k];
      }
      x.rhs[k] =
          job.beta_contact * x.auxiliary[k == 2 ? 3 : k] - x.contact_dual[k == 2 ? 3 : k] - q;
      if (x.pair)
        x.rhs[k] += job.beta_consensus * rep[k] - x.consensus[k];
    }
  }
}
template <bool queued> __global__ void prepare(force_view_t v) {
  unsigned j = blockIdx.y;
  if constexpr (queued) {
    if (j >= *v.active_count)
      return;
    j = v.active_jobs[j];
  }
  prepare_contact(v, j, blockIdx.x * blockDim.x + threadIdx.x);
}
// One full warp owns a body. Each lane updates strided force coordinates;
// small matrix scratch lives in shared memory, not per-thread local arrays.
__device__ __forceinline__ void update_body(force_view_t v, unsigned j, int n, float *m) {
  int lane = threadIdx.x % 32;
  auto &job = v.jobs[j];
  if (job.status || n >= job.bodies)
    return;
  auto &b = v.bodies[j * v.body_capacity + n];
  if (!b.count)
    return;
  auto inc = v.incidences + j * v.incidence_capacity + b.offset;
  float *rhs = m + 36;
  float *proj = m + 42;
  if (job.dirty) {
    for (int k = lane; k < 36; k += 32) {
      float val = 0;
      for (int i = 0; i < b.count; ++i)
        for (int r = 0; r < 3; ++r)
          val += inc[i].jac[6 * r + k / 6] * inc[i].inv * inc[i].jac[6 * r + k % 6];
      m[k] = val;
    }
    __syncwarp(mask);
    for (int k = lane; k < 36; k += 32) {
      float val = k / 6 == k % 6 ? 1 : 0;
      if (!b.boundary)
        for (int r = 0; r < 6; ++r)
          val += job.config.wrench[6 * (k / 6) + r] * m[6 * r + k % 6];
      b.lu[k] = val;
    }
    __syncwarp(mask);
  }
  for (int k = lane; k < 36; k += 32)
    m[k] = b.lu[k];
  __syncwarp(mask);
  if (job.dirty && lane == 0) {
    b.failed = 0;
    // Partial-pivot LU of I + W J^T D^-1 J (generally nonsymmetric).
    for (int k = 0; k < 6; ++k) {
      int p = k;
      for (int r = k + 1; r < 6; ++r)
        if (fabsf(m[6 * r + k]) > fabsf(m[6 * p + k]))
          p = r;
      b.piv[k] = p;
      if (!isfinite(m[6 * p + k]) || m[6 * p + k] == 0) {
        b.failed = 1;
        break;
      }
      for (int c = 0; c < 6; ++c) {
        float t = m[6 * k + c];
        m[6 * k + c] = m[6 * p + c];
        m[6 * p + c] = t;
      }
      for (int r = k + 1; r < 6; ++r) {
        m[6 * r + k] /= m[6 * k + k];
        for (int c = k + 1; c < 6; ++c)
          m[6 * r + c] -= m[6 * r + k] * m[6 * k + c];
      }
    }
  }
  __syncwarp(mask);
  if (job.dirty)
    for (int k = lane; k < 36; k += 32)
      b.lu[k] = m[k];
  // Traverse each lane's coordinates once and reuse the inverse/RHS loads.
  // Keep each component's accumulation and multiplication order unchanged.
  float values[6] = {};
  for (int r = lane; r < 3 * b.count; r += 32) {
    auto const &a = inc[r / 3];
    int axis = r % 3;
    float inv = a.inv, value = a.rhs[axis];
#pragma unroll
    for (int k = 0; k < 6; ++k)
      values[k] += a.jac[6 * axis + k] * inv * value;
  }
  // Lane 0 holds each sum() result; interleaving the six trees keeps
  // their addition order.
  for (int d = 16; d; d >>= 1)
#pragma unroll
    for (int k = 0; k < 6; ++k)
      values[k] += __shfl_down_sync(mask, values[k], d);
  if (lane == 0)
#pragma unroll
    for (int k = 0; k < 6; ++k)
      rhs[k] = values[k];
  __syncwarp(mask);
  if (lane < 6) {
    float val = 0;
    if (!b.boundary)
      for (int k = 0; k < 6; ++k)
        val += job.config.wrench[6 * lane + k] * rhs[k];
    proj[lane] = val;
  }
  __syncwarp(mask);
  if (lane == 0 && !b.failed) {
    float lu[6][6], x[6];
#pragma unroll
    for (int r = 0; r < 6; ++r) {
      x[r] = proj[r];
#pragma unroll
      for (int c = 0; c < 6; ++c)
        lu[r][c] = m[6 * r + c];
    }
    // Apply the row swaps with register selects instead of indexed memory.
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      int p = b.piv[k];
      float t = x[k], swapped = t;
#pragma unroll
      for (int q = 0; q < 6; ++q)
        if (q == p)
          swapped = x[q];
#pragma unroll
      for (int q = 0; q < 6; ++q)
        if (q == p)
          x[q] = t;
      x[k] = swapped;
    }
#pragma unroll
    for (int r = 0; r < 6; ++r) {
#pragma unroll
      for (int c = 0; c < r; ++c)
        x[r] -= lu[r][c] * x[c];
    }
#pragma unroll
    for (int r = 5; r >= 0; --r) {
#pragma unroll
      for (int c = r + 1; c < 6; ++c)
        x[r] -= lu[r][c] * x[c];
      x[r] /= lu[r][r];
    }
#pragma unroll
    for (int r = 0; r < 6; ++r)
      proj[r] = x[r];
  }
  __syncwarp(mask);
  float residual = 0, scale = 0;
  bool failed = b.failed;
  for (int r = lane; r < 3 * b.count; r += 32) {
    auto a = inc[r / 3];
    int k = r % 3;
    float f = a.rhs[k];
    for (int c = 0; c < 6; ++c)
      f -= a.jac[6 * k + c] * proj[c];
    f *= a.inv;
    a.force[k] = f;
    float d = a.rhs[k] - (job.beta_contact + (a.pair ? job.beta_consensus : 0)) * f;
    scale = fmaxf(scale, fmaxf(fabsf(d), fabsf(a.q[k])));
    d += a.q[k] + a.consensus[k] + a.contact_dual[k == 2 ? 3 : k];
    residual += d * d;
    failed = failed || !isfinite(f) || !isfinite(d);
  }
  for (int d = 16; d; d >>= 1) {
    residual += __shfl_down_sync(mask, residual, d);
    scale = fmaxf(scale, __shfl_down_sync(mask, scale, d));
  }
  // Only lane 0 holds the full residual.
  failed = __any_sync(mask, failed || (lane == 0 && !isfinite(residual)));
  if (lane == 0) {
    b.dual = sqrtf(residual);
    b.scale = scale;
    b.failed = failed;
  }
}
template <bool queued> __global__ void bodies(force_view_t v) {
  unsigned j = blockIdx.y;
  if constexpr (queued) {
    if (j >= *v.active_count)
      return;
    j = v.active_jobs[j];
  }
  __shared__ float scratch[4][48];
  int warp = threadIdx.x / 32;
  update_body(v, j, blockIdx.x * 4 + warp, scratch[warp]);
}
__device__ __forceinline__ void project_contact(force_view_t v, unsigned j, int c) {
  auto &job = v.jobs[j];
  if (job.status || c >= job.contacts)
    return;
  auto e = v.contacts[j * v.contact_capacity + c];
  auto inc = v.incidences + j * v.incidence_capacity;
  float beta_contact = job.beta_contact, beta_consensus = job.beta_consensus;
  float eps = job.config.eps, friction = e.friction;
  int first = e.first, second = e.second;
  float rep[3] = {e.representative[0], e.representative[1], e.representative[2]};
  float primal = 0, primal_scale = 0, dual_scale = 0;
  int failed = 0;
  for (int side = 0; side < (second < 0 ? 1 : 2); ++side) {
    auto a = inc[side ? second : first];
    int pair = a.pair;
    float expanded[4] = {a.force[0], a.force[1], eps, a.force[2]};
    float dual[4], x[4];
    for (int k = 0; k < 4; ++k) {
      dual[k] = a.contact_dual[k];
      x[k] = expanded[k] + dual[k] / beta_contact;
    }
    float r = sqrtf(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]), n = x[3];
    if (n < -friction * r) {
      for (int k = 0; k < 4; ++k)
        x[k] = 0;
    } else if (!(r < friction * n)) {
      n = (friction * r + n) / (friction * friction + 1);
      // At the apex r=n=0 the projection is zero (avoid CPU's 0/0).
      float scale = r > 0 ? friction * n / r : 0;
      for (int k = 0; k < 3; ++k)
        x[k] *= scale;
      x[3] = n;
    }
    float consensus = 0, cone = 0;
    for (int k = 0; k < 3; ++k) {
      float force = expanded[k == 2 ? 3 : k];
      float d = force - rep[k];
      consensus += d * d;
      float multiplier = a.consensus[k];
      if (pair) {
        multiplier += beta_consensus * d;
        a.consensus[k] = multiplier;
      }
      primal_scale = fmaxf(primal_scale, fabsf(force));
      dual_scale = fmaxf(dual_scale, fabsf(multiplier));
      failed |= !isfinite(multiplier);
    }
    for (int k = 0; k < 4; ++k) {
      a.auxiliary[k] = x[k];
      float d = expanded[k] - x[k];
      cone += d * d;
      dual[k] += beta_contact * d;
      a.contact_dual[k] = dual[k];
      primal_scale = fmaxf(primal_scale, fabsf(x[k]));
      dual_scale = fmaxf(dual_scale, fabsf(dual[k]));
      failed |= !isfinite(x[k]) || !isfinite(dual[k]);
    }
    primal += sqrtf(consensus) + sqrtf(cone);
  }
  failed |= !isfinite(primal);
  e.primal = primal;
  e.primal_scale = primal_scale;
  e.dual_scale = dual_scale;
  e.failed = failed;
}
template <bool queued> __global__ void project(force_view_t v) {
  unsigned j = blockIdx.y;
  if constexpr (queued) {
    if (j >= *v.active_count)
      return;
    j = v.active_jobs[j];
  }
  project_contact(v, j, blockIdx.x * blockDim.x + threadIdx.x);
}
// Body terms of a sweep's residuals; they are final once bodies update, so
// the tail sums them while other warps project contacts. Values are valid in
// lane 0. Sums keep sum()'s tree; maxima and flags do not depend on order.
struct body_totals_t {
  float dual = 0, scale = 0;
  int factors = 0, failed = 0;
};
__device__ __forceinline__ body_totals_t reduce_bodies(force_view_t v, unsigned j) {
  auto const &job = v.jobs[j];
  int lane = threadIdx.x % 32;
  float dual = 0, ds = 1e-3f, factors = 0;
  int failed = 0;
  for (int n = lane; n < job.bodies; n += 32) {
    auto const &b = v.bodies[j * v.body_capacity + n];
    dual += b.dual;
    ds = fmaxf(ds, b.scale);
    failed |= b.failed;
    factors += b.count != 0;
  }
  for (int d = 16; d; d >>= 1) {
    dual += __shfl_down_sync(mask, dual, d);
    ds = fmaxf(ds, __shfl_down_sync(mask, ds, d));
    factors += __shfl_down_sync(mask, factors, d);
  }
  return {dual, ds, int(factors), __any_sync(mask, failed)};
}
__device__ __forceinline__ void reduce_job(force_view_t v, unsigned j, body_totals_t bodies) {
  auto &job = v.jobs[j];
  if (job.status)
    return;
  int lane = threadIdx.x % 32;
  float primal = 0, ps = 1e-3f, ds = 1e-3f;
  int failed = 0;
  for (int c = lane; c < job.contacts; c += 32) {
    auto const &e = v.contacts[j * v.contact_capacity + c];
    primal += e.primal;
    ps = fmaxf(ps, e.primal_scale);
    ds = fmaxf(ds, e.dual_scale);
    failed |= e.failed;
  }
  for (int d = 16; d; d >>= 1) {
    primal += __shfl_down_sync(mask, primal, d);
    ps = fmaxf(ps, __shfl_down_sync(mask, ps, d));
    ds = fmaxf(ds, __shfl_down_sync(mask, ds, d));
  }
  failed = __any_sync(mask, failed) || bodies.failed;
  if (lane)
    return;
  float dual = bodies.dual;
  ds = fmaxf(ds, bodies.scale);
  int factors = bodies.factors;
  job.primal = primal;
  job.dual = dual;
  ++job.iters;
  if (job.dirty)
    job.factorizations += factors;
  job.dirty = 0;
  if (failed || !isfinite(primal) || !isfinite(dual)) {
    job.status = 3;
    return;
  }
  if (job.iters % job.config.interval == 0) {
    float ratio = dual > 0 ? sqrtf((primal / ps) / (dual / ds)) : 1;
    if (isfinite(ratio) && ratio > 0) {
      job.beta_contact *= ratio;
      job.beta_consensus *= ratio;
      ++job.beta_updates;
      job.dirty = 1;
      if (!isfinite(job.beta_contact) || !isfinite(job.beta_consensus) || job.beta_contact <= 0 ||
          job.beta_consensus <= 0) {
        job.status = 3;
        return;
      }
    }
  }
  if (primal < job.config.tol_abs + job.config.tol_rel * ps &&
      dual < job.config.tol_abs + job.config.tol_rel * ds)
    job.status = 1;
  else if (job.iters >= job.config.max_iters)
    job.status = 2;
}
template <bool queued> __global__ void reduce(force_view_t v) {
  unsigned j = blockIdx.x;
  if constexpr (queued) {
    if (j >= *v.active_count)
      return;
    j = v.active_jobs[j];
  }
  reduce_job(v, j, reduce_bodies(v, j));
}
// One block owns every phase of a scene, so block barriers provide the
// dependencies otherwise enforced by separate kernel launches. Keep the same
// per-body warp reductions and scene reduction order as the full-grid path.
constexpr int tail_warps = 32;
__global__ void __launch_bounds__(32 * tail_warps) tail(force_view_t v, int sweeps) {
  unsigned j = blockIdx.x;
  if (j >= *v.active_count)
    return;
  j = v.active_jobs[j];
  auto &job = v.jobs[j];
  __shared__ float scratch[tail_warps][48];
  __shared__ body_totals_t bodies;
  int warp = threadIdx.x / 32;
  for (int iter = 0; iter < sweeps; ++iter) {
    if (job.status)
      break;
    for (int c = threadIdx.x; c < job.contacts; c += blockDim.x)
      prepare_contact(v, j, c);
    __syncthreads();
    for (int n = warp; n < job.bodies; n += tail_warps)
      update_body(v, j, n, scratch[warp]);
    __syncthreads();
    for (int c = threadIdx.x; c < job.contacts; c += blockDim.x)
      project_contact(v, j, c);
    if (warp == tail_warps - 1) {
      auto totals = reduce_bodies(v, j);
      if (threadIdx.x % 32 == 0)
        bodies = totals;
    }
    __syncthreads();
    if (warp == 0)
      reduce_job(v, j, bodies);
    __syncthreads();
  }
}
__global__ void finish_bodies(force_view_t v) {
  int lane = threadIdx.x % 32, n = blockIdx.x * 4 + threadIdx.x / 32;
  auto const &job = v.jobs[blockIdx.y];
  if (job.status >= 3 || !job.status || n >= job.bodies)
    return;
  auto &b = v.bodies[blockIdx.y * v.body_capacity + n];
  auto inc = v.incidences + blockIdx.y * v.incidence_capacity + b.offset;
  for (int k = 0; k < 6; ++k) {
    float val = 0;
    for (int r = lane; r < 3 * b.count; r += 32)
      val += inc[r / 3].jac[6 * (r % 3) + k] * inc[r / 3].force[r % 3];
    val = sum(val);
    if (lane == k)
      b.wrench[k] = val - (k == 2 ? b.mass * job.config.gravity : 0) + b.load[k];
  }
  __syncwarp(mask);
  float reg = 0, comp = 0;
  for (int r = lane; r < 3 * b.count; r += 32) {
    auto const &a = inc[r / 3];
    float sq = a.force[r % 3] * a.force[r % 3];
    reg += .5f * job.config.rho * (a.pair ? .5f : 1.f) * sq;
    if (!b.boundary && b.candidate)
      comp += .5f * job.config.k_comp * a.gap_sq * sq;
  }
  reg = sum(reg);
  comp = sum(comp);
  if (lane == 0) {
    b.c_reg = reg;
    b.c_comp = comp;
    b.c_feq = 0;
    if (!b.boundary && b.count)
      for (int r = 0; r < 6; ++r)
        for (int c = 0; c < 6; ++c)
          b.c_feq += .5f * b.wrench[r] * job.config.wrench[6 * r + c] * b.wrench[c];
    b.failed |= !isfinite(b.c_feq) || !isfinite(reg) || !isfinite(comp);
    for (int k = 0; k < 6; ++k)
      b.failed |= !isfinite(b.wrench[k]);
  }
}
__global__ void finish_contacts(force_view_t v) {
  auto const &job = v.jobs[blockIdx.y];
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (job.status >= 3 || !job.status || c >= job.contacts)
    return;
  auto e = v.contacts[blockIdx.y * v.contact_capacity + c];
  auto inc = v.incidences + blockIdx.y * v.incidence_capacity;
  float r = sqrtf(e.representative[0] * e.representative[0] +
                  e.representative[1] * e.representative[1] + job.config.eps * job.config.eps);
  float grad[3] = {e.representative[0] / r, e.representative[1] / r, -e.friction};
  float dot = 0, norm = 0;
  for (int k = 0; k < 3; ++k) {
    float diff = 0;
    for (int side = 0; side < (e.second < 0 ? 1 : 2); ++side) {
      auto const &a = inc[side ? e.second : e.first];
      auto const &b = v.bodies[blockIdx.y * v.body_capacity + a.body];
      diff += a.base * e.representative[k];
      if (!b.boundary)
        for (int t = 0; t < 6; ++t)
          for (int u = 0; u < 6; ++u)
            diff += a.jac[6 * k + t] * job.config.wrench[6 * t + u] * b.wrench[u];
    }
    dot += grad[k] * diff;
    norm += grad[k] * grad[k];
  }
  e.multiplier = job.iters && norm > 0 ? fmaxf(-dot / norm, 0.f) : 0;
  e.violation = fmaxf(0, r - e.friction * e.representative[2]);
  e.failed |= !isfinite(e.multiplier) || !isfinite(r);
}
__global__ void finish_jobs(force_view_t v) {
  auto &job = v.jobs[blockIdx.x];
  if (job.status >= 3 || !job.status)
    return;
  int lane = threadIdx.x;
  float feq = 0, comp = 0, reg = 0, cone = 0;
  bool failed = false;
  for (int n = lane; n < job.bodies; n += 32) {
    auto const &b = v.bodies[blockIdx.x * v.body_capacity + n];
    feq += b.c_feq;
    comp += b.c_comp;
    reg += b.c_reg;
    failed |= b.failed;
  }
  for (int c = lane; c < job.contacts; c += 32) {
    auto const &e = v.contacts[blockIdx.x * v.contact_capacity + c];
    cone = fmaxf(cone, e.violation);
    failed |= e.failed;
  }
  feq = sum(feq);
  comp = sum(comp);
  reg = sum(reg);
  cone = maximum(cone);
  failed = __any_sync(mask, failed || !isfinite(feq) || !isfinite(comp) || !isfinite(reg));
  if (!lane) {
    job.c_feq = feq;
    job.c_comp = comp;
    job.c_reg = reg;
    job.cone_violation = cone;
    if (failed)
      job.status = 3;
  }
}
} // namespace
template <bool queued>
void launch_sweep(force_view_t v, cudaStream_t stream, std::size_t slots) {
  dim3 contacts((v.contact_capacity + 127) / 128, slots);
  dim3 nodes((v.body_capacity + 3) / 4, slots);
  prepare<queued><<<contacts, 128, 0, stream>>>(v);
  bodies<queued><<<nodes, 128, 0, stream>>>(v);
  project<queued><<<contacts, 128, 0, stream>>>(v);
  reduce<queued><<<slots, 32, 0, stream>>>(v);
}
void force_tail(force_view_t v, cudaStream_t stream, std::size_t slots, int sweeps) {
  tail<<<slots, 32 * tail_warps, 0, stream>>>(v, sweeps);
}
void force_sweep(force_view_t v, cudaStream_t stream, std::size_t slots) {
  if (v.active_jobs && slots && slots <= force_tail_limit) {
    force_tail(v, stream, slots, 1);
    return;
  }
  if (v.active_jobs && slots < v.batch)
    launch_sweep<true>(v, stream, slots);
  else
    launch_sweep<false>(v, stream, v.batch);
}
void force_finish(force_view_t v, cudaStream_t stream) {
  finish_bodies<<<dim3((v.body_capacity + 3) / 4, v.batch), 128, 0, stream>>>(v);
  finish_contacts<<<dim3((v.contact_capacity + 127) / 128, v.batch), 128, 0, stream>>>(v);
  finish_jobs<<<v.batch, 32, 0, stream>>>(v);
}
} // namespace stacking_core::cuda_detail
