#include <algorithm>
#include "queries.cuh"
#include "support.cuh"
#include <math_constants.h>
#include <stdexcept>

namespace stacking_core::cuda_detail {
namespace {
__device__ bool valid_support(support_result_t const &s) {
  return isfinite(s.h) && finite(s.point) && finite(s.dx);
}
// Write directly to the output: never create a full per-thread result object.
__device__ void clear_result(cuda_query_result_t &out) {
  unsigned lane = threadIdx.x & 31;
  if (lane == 0) {
    out.status = cuda_query_status_e::success;
    out.termination = cuda_termination_e::converged;
    out.iters = 0;
    out.residual = 0;
    out.linear_residual = 0;
    out.height = 0;
    out.gap = 0;
    out.geometry_first = 0;
    out.geometry_second = 0;
  }
  if (lane < 3) {
    out.point_first[lane] = 0;
    out.point_second[lane] = 0;
    out.normal[lane] = 0;
  }
  if (lane < 9)
    out.ds_dx[lane] = 0;
  if (lane < 12)
    out.d_gap[lane] = 0;
  for (unsigned i = lane; i < 36; i += 32) {
    out.d_point_first[i] = 0;
    out.d_point_second[i] = 0;
    out.d_normal[i] = 0;
  }
  __syncwarp();
}
__device__ void clear_result(contact_query_result_t &out) {
  unsigned lane = threadIdx.x & 31;
  if (lane == 0) {
    out.status = cuda_query_status_e::success;
    out.termination = cuda_termination_e::converged;
    out.iters = 0;
    out.residual = out.gap = 0;
    out.geometry_first = out.geometry_second = 0;
  }
  if (lane < 3)
    out.point_first[lane] = out.point_second[lane] = out.normal[lane] = 0;
  __syncwarp();
}
template <typename Result>
__device__ void status(Result &out, cuda_query_status_e value) {
  if ((threadIdx.x & 31) == 0)
    out.status = value;
}
template <typename Result>
__device__ bool validate(scene_data_t scene, cuda_query_t q, bool pair,
                         Result &out) {
  if (q.job >= scene.batch) {
    status(out, cuda_query_status_e::invalid_input);
    return false;
  }
  auto const &job = scene.jobs[q.job];
  if (job.status != cuda_status_e::ready) {
    status(out, cuda_query_status_e::inactive_job);
    return false;
  }
  if (q.first >= job.body_count ||
      (pair && (q.second >= job.body_count || q.first == q.second))) {
    status(out, cuda_query_status_e::invalid_input);
    return false;
  }
  return true;
}
__device__ __forceinline__ void evaluate_support(scene_data_t scene,
                                                 cuda_query_t const *queries,
                                                 cuda_query_result_t *results,
                                                 std::size_t index) {
  auto q = queries[index];
  if (q.kind == cuda_query_kind_e::contact ||
      q.kind == cuda_query_kind_e::hausdorff)
    return;
  auto &out = results[index];
  clear_result(out);
  if (!validate(scene, q, false, out))
    return;
  auto const &body = scene.bodies[q.job * scene.body_capacity + q.first];
  auto model = scene.models[body.model];
  auto dir = vec(q.direction[0], q.direction[1], q.direction[2]);
  if (!finite(dir) || !isfinite(norm(dir)) || norm(dir) == 0 ||
      !isfinite(q.bound)) {
    status(out, cuda_query_status_e::invalid_input);
    return;
  }
  float bound = q.bound;
  auto normal = dir;
  if (q.kind == cuda_query_kind_e::ground) {
    float const length = norm(normal);
    normal = normal * (1.f / length);
    bound /= length;
    dir = -normal; // Minimum support in the plane normal direction.
  }
  support_result_t s;
  if (q.kind == cuda_query_kind_e::body_support ||
      q.kind == cuda_query_kind_e::box) {
    if (!body_support(model, body, dir, s)) {
      status(out, cuda_query_status_e::unsupported_geometry);
      return;
    }
  } else if (q.kind == cuda_query_kind_e::geometry_support ||
             q.kind == cuda_query_kind_e::ground) {
    if (q.geometry_first >= body.geometry_count) {
      status(out, cuda_query_status_e::invalid_input);
      return;
    }
    auto const &g = model.geometries[q.geometry_first];
    if (g.kind != cuda_geometry_e::dsf_vert) {
      status(out, cuda_query_status_e::unsupported_geometry);
      return;
    }
    s = support(load_support(model, g, body.frame_from_body), dir);
    s.geometry = q.geometry_first;
  } else {
    status(out, cuda_query_status_e::invalid_input);
    return;
  }
  if (!valid_support(s)) {
    status(out, cuda_query_status_e::nonfinite);
    return;
  }
  unsigned lane = threadIdx.x & 31;
  float gap = q.kind == cuda_query_kind_e::ground
                  ? dot(normal, s.point) - bound
                  : (q.kind == cuda_query_kind_e::box
                         ? fmaxf(0.f, dot(dir, s.point) - q.bound)
                         : 0.f);
  if (lane == 0) {
    out.height = s.h;
    out.gap = gap;
    out.geometry_first = s.geometry;
    for (int r = 0; r < 3; ++r) {
      out.point_first[r] = s.point(r);
      out.normal[r] = q.kind == cuda_query_kind_e::ground ? normal(r) : dir(r);
    }
  }
#pragma unroll
  for (int r = 0; r < 3; ++r)
#pragma unroll
    for (int c = 0; c < 3; ++c)
      if (lane == r * 3 + c)
        out.ds_dx[r * 3 + c] = s.dx(r, c);
  bool valid = isfinite(gap);
  if (lane < 6) {
    auto column = support_column(s, body.frame_from_body, dir, lane);
    for (int r = 0; r < 3; ++r)
      out.d_point_first[r * 12 + lane] = column(r);
    float dg =
        q.kind == cuda_query_kind_e::ground
            ? dot(normal, column)
            : (q.kind == cuda_query_kind_e::box && gap > 0 ? dot(dir, column)
                                                           : 0.f);
    out.d_gap[lane] = dg;
    valid = valid && finite(column) && isfinite(dg);
  }
  if (!__all_sync(0xffffffffu, valid))
    status(out, cuda_query_status_e::nonfinite);
}

constexpr unsigned hausdorff_warps = 4, hausdorff_trials = 64;
// body_support with one component per warp of the block. Every warp folds the
// block's results in component order, so each holds the serial first maximum.
template <bool Hessian = true>
__device__ bool block_body_support(model_view_t model, cuda_body_t const &body,
                                   vec_t dir, support_result_t &result) {
  __shared__ support_result_t supports[hausdorff_warps];
  __shared__ bool valid[hausdorff_warps];
  unsigned warp = threadIdx.x / 32;
  bool found = false;
  for (unsigned base = 0; base < body.geometry_count; base += hausdorff_warps) {
    unsigned i = base + warp;
    bool ok = i < body.geometry_count &&
              model.geometries[i].kind == cuda_geometry_e::dsf_vert;
    support_result_t candidate;
    if (ok) {
      candidate = support<Hessian>(
          load_support(model, model.geometries[i], body.frame_from_body), dir);
      candidate.geometry = i;
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
      valid[warp] = ok;
      supports[warp] = candidate;
    }
    __syncthreads();
    for (unsigned w = 0; w < hausdorff_warps; ++w)
      if (valid[w] && (!found || supports[w].h > result.h)) {
        result = supports[w];
        found = true;
      }
  }
  return found;
}
template <bool Block, bool Hessian = true>
__device__ bool candidate_support(model_view_t model, cuda_body_t const &body,
                                  vec_t dir, support_result_t &result) {
  if constexpr (Block)
    return block_body_support<Hessian>(model, body, dir, result);
  else
    return body_support<Hessian>(model, body, dir, result);
}
// With Block, every warp of the block runs the same search in step and splits
// only the candidate's components; warps write their own copy of the result.
template <bool Hausdorff, bool Derivatives = true, typename Result,
          bool Block = false>
__device__ __forceinline__ void
evaluate_contact(scene_data_t scene, cuda_query_t const *queries,
                 Result *results, std::size_t index,
                 cuda_direction_config_t config,
                 cuda_direction_config_t const *configs,
                 unsigned target_geometry = 0, Result *slot = nullptr) {
  auto q = queries[index];
  if constexpr (Hausdorff)
    q.geometry_first = target_geometry;
  if (q.kind !=
      (Hausdorff ? cuda_query_kind_e::hausdorff : cuda_query_kind_e::contact))
    return;
  auto &out = slot ? *slot : results[index];
  if (configs)
    config = configs[q.job];
  vec_t warm = vec(0, 0, 0);
  // Separated convex geometries have one optimal direction; a penetrating
  // pair may have several, and starts from the centers like the CPU.
  if (!Hausdorff && config.warm_start &&
      out.status == cuda_query_status_e::success && out.gap > 0.f)
    warm = vec(out.normal[0], out.normal[1], out.normal[2]);
  clear_result(out);
  if (!validate(scene, q, true, out))
    return;
  unsigned lane = threadIdx.x & 31;
  auto first = scene.bodies[q.job * scene.body_capacity + q.first];
  auto second = scene.bodies[q.job * scene.body_capacity + q.second];
  // Translation cancels from the directional objective. Keep witnesses local
  // until output so large world coordinates do not erase the tangent residual.
  auto origin = position(first.frame_from_body);
  for (int k = 0; k < 3; ++k) {
    first.frame_from_body.value[k] = 0;
    second.frame_from_body.value[k] -= origin(k);
  }
  auto m1 = scene.models[first.model], m2 = scene.models[second.model];
  support_cache_t cache1, cache2;
  vec_t center1, center2;
  if constexpr (!Hausdorff) {
    if (q.geometry_first >= first.geometry_count ||
        q.geometry_second >= second.geometry_count) {
      status(out, cuda_query_status_e::invalid_input);
      return;
    }
    auto const &g1 = m1.geometries[q.geometry_first];
    auto const &g2 = m2.geometries[q.geometry_second];
    if (g1.kind != cuda_geometry_e::dsf_vert ||
        g2.kind != cuda_geometry_e::dsf_vert) {
      status(out, cuda_query_status_e::unsupported_geometry);
      return;
    }
    cache1 = load_support(m1, g1, first.frame_from_body);
    cache2 = load_support(m2, g2, second.frame_from_body);
    center1 = position(cache1.pose);
    center2 = position(cache2.pose);
  } else {
    if (q.geometry_first >= first.geometry_count ||
        m1.geometries[q.geometry_first].kind != cuda_geometry_e::dsf_vert) {
      status(out, cuda_query_status_e::unsupported_geometry);
      return;
    }
    cache1 = load_support(m1, m1.geometries[q.geometry_first], first.frame_from_body);
    center1 = position(cache1.pose);
    center2 = body_center(m2, second);
  }
  auto dir = center2 - center1;
  dir = finite(dir) && norm(dir) > (Hausdorff ? 1e-6f : 0.f) ? unit(dir)
                                                             : vec(0, 0, 1);
  if (finite(warm) && norm(warm) > 0.5f)
    dir = unit(warm);
  float radius = config.radius_init;
  cuda_termination_e termination = cuda_termination_e::iteration_limit;
  support_result_t a, b;
  for (int iter = 0; iter < config.max_iters; ++iter) {
    if (lane == 0)
      out.iters = iter + 1;
    if constexpr (Hausdorff) {
      a = support(cache1, dir);
      a.geometry = q.geometry_first;
      if (!candidate_support<Block>(m2, second, dir, b)) {
        status(out, cuda_query_status_e::unsupported_geometry);
        return;
      }
    } else {
      a = support(cache1, dir);
      b = support(cache2, -dir);
    }
    if (!valid_support(a) || !valid_support(b)) {
      status(out, cuda_query_status_e::nonfinite);
      return;
    }
    // Match cuDSF's lane-0 trust-region update and broadcast the next
    // direction.
    vec_t trial;
    float f = 0, pred = 0;
    bool boundary = false;
    int stop = 0;
    if (lane == 0) {
      auto grad = a.point - b.point;
      auto projected = grad - dir * dot(grad, dir);
      if (norm(projected) <= config.dir_tol)
        stop = 1;
      else {
        f = Hausdorff ? a.h - b.h : a.h + b.h;
        auto V = tangent(dir, Hausdorff);
        auto g = trans(V) * projected;
        auto H = trans(V) * (Hausdorff ? a.dx - b.dx : a.dx + b.dx) * V;
        H(0, 0) -= dot(grad, dir);
        H(1, 1) -= dot(grad, dir);
        auto step = tcg(-g, H, config.subproblem_tol, radius);
        boundary = step.boundary;
        if (!finite(step.value))
          stop = 3;
        trial = unit(dir + V * step.value);
        if (!stop && trial(0) == dir(0) && trial(1) == dir(1) &&
            trial(2) == dir(2))
          stop = 2;
        pred = -(dot(g, step.value) + .5f * dot(step.value, H * step.value));
      }
    }
    stop = broadcast(stop);
    if (stop) {
      if (stop == 3) {
        status(out, cuda_query_status_e::nonfinite);
        return;
      }
      termination = stop == 1 ? cuda_termination_e::converged
                              : cuda_termination_e::stalled;
      break;
    }
    trial = broadcast(trial);
    support_result_t next_a, next_b;
    if constexpr (Hausdorff) {
      next_a = support<false>(cache1, trial);
      candidate_support<Block, false>(m2, second, trial, next_b);
    } else {
      next_a = support<false>(cache1, trial);
      next_b = support<false>(cache2, -trial);
    }
    if (lane == 0) {
      float f_next = Hausdorff ? next_a.h - next_b.h : next_a.h + next_b.h;
      float rho =
          isfinite(f_next) && pred > 0 ? (f - f_next) / pred : -CUDART_INF_F;
      // FP32 objective values can round to the same number near stationarity.
      // Resolve only these ties by the independently evaluated tangent
      // residual.
      auto old_delta = a.point - b.point,
           new_delta = next_a.point - next_b.point;
      float old_residual = norm(old_delta - dir * dot(old_delta, dir));
      float new_residual = norm(new_delta - trial * dot(new_delta, trial));
      float roundoff =
          8 * FLT_EPSILON *
          (fabsf(a.h) + fabsf(b.h) + fabsf(next_a.h) + fabsf(next_b.h));
      if (pred > 0 && pred <= roundoff && fabsf(f - f_next) <= roundoff &&
          new_residual < old_residual)
        rho = 1.f;
      if (rho > config.gain_lower / 2)
        dir = trial;
      if (rho < config.gain_lower)
        radius *= config.radius_reduction;
      else if (rho > config.gain_upper && boundary)
        radius = fminf(config.radius_expansion * radius, 1.f);
      if (radius <= FLT_EPSILON * FLT_EPSILON)
        stop = 2;
    }
    dir = broadcast(dir);
    stop = broadcast(stop);
    if (stop) {
      termination = cuda_termination_e::stalled;
      break;
    }
  }
  if constexpr (Hausdorff) {
    a = support(cache1, dir);
    a.geometry = q.geometry_first;
    candidate_support<Block>(m2, second, dir, b);
  } else {
    a = support(cache1, dir);
    b = support(cache2, -dir);
  }
  if (!valid_support(a) || !valid_support(b)) {
    status(out, cuda_query_status_e::nonfinite);
    return;
  }
  auto delta = a.point - b.point;
  auto P = identity() - dir * trans(dir);
  float residual = norm(delta - dir * dot(delta, dir));
  float sign = dot(-delta, dir) >= 0 ? 1.f : -1.f;
  float gap = Hausdorff ? dot(delta, dir) : sign * norm(delta);
  if (lane == 0) {
    out.residual = residual;
    out.gap = gap;
    out.termination = residual <= config.dir_tol ? cuda_termination_e::converged
                                                 : termination;
    out.geometry_first = Hausdorff ? a.geometry : q.geometry_first;
    out.geometry_second = Hausdorff ? b.geometry : q.geometry_second;
    for (int r = 0; r < 3; ++r) {
      out.point_first[r] = origin(r) + a.point(r);
      out.point_second[r] = origin(r) + b.point(r);
      out.normal[r] = dir(r);
    }
  }
  if constexpr (!Hausdorff) {
    // Recentering improves arithmetic, but the uploaded world poses were
    // already rounded to FP32. Keep that input uncertainty in the gap guard.
    float resolution =
        8 * FLT_EPSILON * fmaxf(norm(origin + a.point), norm(origin + b.point));
    if (norm(delta) <= resolution) {
      status(out, cuda_query_status_e::ill_conditioned);
      return;
    }
  }
  if constexpr (!Derivatives) {
    if (!isfinite(gap) || !isfinite(residual) || !finite(dir))
      status(out, cuda_query_status_e::nonfinite);
  } else {
    auto A = dir * trans(delta) + identity() * dot(dir, delta) -
             P * (Hausdorff ? a.dx - b.dx : a.dx + b.dx);
    factor_t factor;
    if (lane == 0)
      factor = factor3(A);
    factor = broadcast(factor);
    if (!factor.valid) {
      status(out, cuda_query_status_e::ill_conditioned);
      return;
    }
    float error = 0;
    bool valid = isfinite(gap);
    if (lane < 12) {
      vec_t j1, j2;
      if (lane < 6)
        j1 = support_column(a, first.frame_from_body, dir, lane);
      else
        j2 = support_column(b, second.frame_from_body, Hausdorff ? dir : -dir,
                            lane - 6);
      auto J = j1 - j2;
      auto rhs = P * J;
      auto D = solve_column(factor, rhs);
      float scale = 0, denom = FLT_MIN;
      for (float v : A.v)
        scale = fmaxf(scale, fabsf(v));
      auto difference = A * D - rhs;
      for (int r = 0; r < 3; ++r) {
        error = fmaxf(error, fabsf(difference(r)));
        denom = fmaxf(denom, fabsf(rhs(r)) + scale * fabsf(D(r)));
      }
      error /= denom;
      auto d1 = a.dx * D + j1;
      auto d2 = (b.dx * D) * (Hausdorff ? 1.f : -1.f) + j2;
      auto dn = P * D;
      float dg = Hausdorff
                     ? dot(delta, D) + dot(dir, J)
                     : (norm(delta) > 0
                            ? sign * dot(-delta * (1.f / norm(delta)), d2 - d1)
                            : 0.f);
      valid = valid && finite(D) && finite(d1) && finite(d2) && finite(dn) &&
              isfinite(dg) && isfinite(error);
      out.d_gap[lane] = dg;
      for (int r = 0; r < 3; ++r) {
        out.d_point_first[r * 12 + lane] = d1(r);
        out.d_point_second[r * 12 + lane] = d2(r);
        out.d_normal[r * 12 + lane] = dn(r);
      }
    }
    bool all_valid = __all_sync(0xffffffffu, valid);
    error = warp_max(error);
    if (lane == 0) {
      out.linear_residual = error;
      if (!all_valid)
        out.status = cuda_query_status_e::nonfinite;
      else if (error > 64 * FLT_EPSILON)
        out.status = cuda_query_status_e::ill_conditioned;
    }
  }
}
// Select an alternative target component by its optimized signed margin.
// Reuse the output slot for scalar trials, then compute the winning derivative.
// Single-component targets retain one solve; no full result is held per lane.
__device__ void evaluate_hausdorff(scene_data_t scene,
                                  cuda_query_t const *queries,
                                  cuda_query_result_t *results, std::size_t index,
                                  cuda_direction_config_t config,
                                  cuda_direction_config_t const *configs) {
  auto q = queries[index];
  if (q.kind != cuda_query_kind_e::hausdorff)
    return;
  auto &out = results[index];
  clear_result(out);
  if (!validate(scene, q, true, out))
    return;
  auto const &body = scene.bodies[q.job * scene.body_capacity + q.first];
  auto model = scene.models[body.model];
  unsigned count = 0, best = 0;
  for (unsigned i = 0; i < body.geometry_count; ++i)
    if (model.geometries[i].kind == cuda_geometry_e::dsf_vert) {
      if (!count)
        best = i;
      ++count;
    }
  if (!count) {
    status(out, cuda_query_status_e::unsupported_geometry);
    return;
  }
  if (count > 1) {
    float best_gap = -CUDART_INF_F;
    for (unsigned i = 0; i < body.geometry_count; ++i) {
      if (model.geometries[i].kind != cuda_geometry_e::dsf_vert)
        continue;
      evaluate_contact<true, false>(scene, queries, results, index, config, configs, i);
      __syncwarp();
      if (out.status != cuda_query_status_e::success)
        return;
      if (out.gap > best_gap) {
        best_gap = out.gap;
        best = i;
      }
      __syncwarp();
    }
  }
  evaluate_contact<true>(scene, queries, results, index, config, configs, best);
}

// One warp owns one query, including all reductions in the evaluator.
__global__ void support_kernel(scene_data_t scene, cuda_query_t const *queries,
                               cuda_query_result_t *results, std::size_t count,
                               unsigned const *active) {
  auto index =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (index < count && (!active || active[index]))
    evaluate_support(scene, queries, results, index);
}
template <bool Hausdorff>
__global__ void contact_kernel(scene_data_t scene, cuda_query_t const *queries,
                               cuda_query_result_t *results, std::size_t count,
                               cuda_direction_config_t config,
                               unsigned const *active,
                               cuda_direction_config_t const *configs) {
  auto index =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (index < count && (!active || active[index])) {
    if constexpr (Hausdorff)
      evaluate_hausdorff(scene, queries, results, index, config, configs);
    else
      evaluate_contact<false>(scene, queries, results, index, config, configs);
  }
}
__global__ void simulation_contacts(scene_data_t scene,
                                    cuda_query_t const *queries,
                                    contact_query_result_t *results,
                                    query_queue_t queue) {
  for (std::size_t j = blockIdx.y; j < scene.batch; j += gridDim.y) {
    auto base = j * queue.capacity;
    unsigned count = queue.counts[3 * j + 1];
    for (unsigned i = blockIdx.x * 4 + threadIdx.x / 32; i < count;
         i += gridDim.x * 4) {
      auto index = base + queue.indices[base + queue.contact_offset + i];
      evaluate_contact<false, false>(scene, queries, results, index, {}, nullptr);
      __syncwarp();
    }
  }
}
// The grid's y extent: one block row per job, up to CUDA's limit.
unsigned job_blocks(std::size_t batch) {
  return static_cast<unsigned>(std::min<std::size_t>(batch, 65535));
}
// Compact per-job queues avoid a device-to-host count readback. A bounded
// number of warps drains each queue; padded feature slots remain stable.
template <int Kind>
__device__ void drain_queue(scene_data_t scene, cuda_query_t const *queries,
                            cuda_query_result_t *results, query_queue_t queue,
                            cuda_direction_config_t config,
                            cuda_direction_config_t const *configs,
                            unsigned block, unsigned blocks) {
  auto offset =
      Kind == 0 ? 0
                : (Kind == 1 ? queue.contact_offset : queue.hausdorff_offset);
  // Jobs beyond the grid's y limit stride over the launched blocks.
  for (std::size_t j = blockIdx.y; j < scene.batch; j += gridDim.y) {
    auto base = j * queue.capacity;
    unsigned count = queue.counts[3 * j + Kind];
    for (unsigned i = block * 4 + threadIdx.x / 32; i < count; i += blocks * 4) {
      auto index = base + queue.indices[base + offset + i];
      if constexpr (Kind == 0)
        evaluate_support(scene, queries, results, index);
      else if constexpr (Kind == 2)
        evaluate_hausdorff(scene, queries, results, index, config, configs);
      else
        evaluate_contact<false>(scene, queries, results, index, config, configs);
      __syncwarp();
    }
  }
}
// A single-component target runs one search on all warps, which split the
// candidate's components. A composite target's component trials are independent: each clears its own
// result and starts from the body centers. The block's warps share them; warp 0
// then applies evaluate_hausdorff's ordered selection (the first failed trial is
// returned, recomputed in place; the first maximum gap wins) and the final solve.
__device__ void evaluate_hausdorff_block(scene_data_t scene,
                                         cuda_query_t const *queries,
                                         cuda_query_result_t *results,
                                         std::size_t index,
                                         cuda_direction_config_t const *configs) {
  __shared__ alignas(cuda_query_result_t) unsigned char
      storage[hausdorff_warps * sizeof(cuda_query_result_t)];
  __shared__ unsigned geometry[hausdorff_trials];
  __shared__ float gaps[hausdorff_trials];
  __shared__ bool failed[hausdorff_trials];
  __shared__ bool valid;
  auto slot = reinterpret_cast<cuda_query_result_t *>(storage) + threadIdx.x / 32;
  unsigned warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  auto q = queries[index];
  if (q.kind != cuda_query_kind_e::hausdorff)
    return;
  unsigned count = 0, first = 0;
  if (q.job < scene.batch && q.first < scene.jobs[q.job].body_count) {
    auto const &body = scene.bodies[q.job * scene.body_capacity + q.first];
    auto model = scene.models[body.model];
    for (unsigned i = 0; i < body.geometry_count; ++i)
      if (model.geometries[i].kind == cuda_geometry_e::dsf_vert) {
        if (count < hausdorff_trials && threadIdx.x == 0)
          geometry[count] = i;
        if (!count)
          first = i;
        ++count;
      }
  }
  if (count == 1) {
    evaluate_contact<true, true, cuda_query_result_t, true>(
        scene, queries, results, index, {}, configs, first, warp ? slot : nullptr);
    __syncthreads();
    return;
  }
  if (count < 2 || count > hausdorff_trials) {
    if (warp == 0)
      evaluate_hausdorff(scene, queries, results, index, {}, configs);
    __syncthreads();
    return;
  }
  auto &out = results[index];
  if (warp == 0) {
    clear_result(out);
    bool ok = validate(scene, q, true, out);
    if (lane == 0)
      valid = ok;
  }
  __syncthreads();
  if (!valid)
    return;
  for (unsigned t = warp; t < count; t += hausdorff_warps) {
    evaluate_contact<true, false>(scene, queries, results, index, {}, configs,
                                  geometry[t], slot);
    if (lane == 0) {
      failed[t] = slot->status != cuda_query_status_e::success;
      gaps[t] = slot->gap;
    }
    __syncwarp();
  }
  __syncthreads();
  if (warp == 0) {
    float best_gap = -CUDART_INF_F;
    unsigned best = geometry[0];
    for (unsigned t = 0; t < count; ++t) {
      if (failed[t]) {
        evaluate_contact<true, false>(scene, queries, results, index, {}, configs,
                                      geometry[t]);
        best = ~0u;
        break;
      }
      if (gaps[t] > best_gap) {
        best_gap = gaps[t];
        best = geometry[t];
      }
    }
    if (best != ~0u)
      evaluate_contact<true>(scene, queries, results, index, {}, configs, best);
  }
  __syncthreads();
}
// Each query writes only its own result, so the kinds need no ordering. The
// Hausdorff path needs far more registers than contact and support queries;
// a separate kernel keeps it from limiting their occupancy.
__global__ void queued_hausdorff(scene_data_t scene,
                                 cuda_query_t const *queries,
                                 cuda_query_result_t *results,
                                 query_queue_t queue,
                                 cuda_direction_config_t const *configs) {
  for (std::size_t j = blockIdx.y; j < scene.batch; j += gridDim.y) {
    auto base = j * queue.capacity;
    unsigned count = queue.counts[3 * j + 2];
    for (unsigned i = 0; i < count; ++i)
      evaluate_hausdorff_block(scene, queries, results,
                               base + queue.indices[base + queue.hausdorff_offset + i],
                               configs);
  }
}
__global__ void queued_queries(scene_data_t scene, cuda_query_t const *queries,
                               cuda_query_result_t *results,
                               query_queue_t queue,
                               cuda_direction_config_t config) {
  if (blockIdx.x < 4)
    drain_queue<1>(scene, queries, results, queue, config, nullptr, blockIdx.x,
                   4);
  else
    drain_queue<0>(scene, queries, results, queue, config, nullptr, 0, 1);
}
} // namespace
void launch_contact_queries(scene_data_t scene, cuda_query_t const *queries,
                            contact_query_result_t *results,
                            query_queue_t queue, cudaStream_t stream) {
  if (scene.batch)
    simulation_contacts<<<dim3(16, job_blocks(scene.batch)), 128, 0, stream>>>(
        scene, queries, results, queue);
}
void launch_queries(scene_data_t scene, cuda_query_t const *queries,
                    cuda_query_result_t *results, std::size_t count,
                    cuda_direction_config_t config, unsigned kinds,
                    cudaStream_t stream, unsigned const *active,
                    cuda_direction_config_t const *configs) {
  if (!count)
    return;
  unsigned blocks = static_cast<unsigned>((count + 3) / 4);
  if (kinds & 1)
    support_kernel<<<blocks, 128, 0, stream>>>(scene, queries, results, count,
                                               active);
  if (kinds & 2)
    contact_kernel<false><<<blocks, 128, 0, stream>>>(
        scene, queries, results, count, config, active, configs);
  if (kinds & 4)
    contact_kernel<true><<<blocks, 128, 0, stream>>>(
        scene, queries, results, count, config, active, configs);
  auto error = cudaGetLastError();
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}
void launch_queued_queries(scene_data_t scene, cuda_query_t const *queries,
                           cuda_query_result_t *results, query_queue_t queue,
                           cuda_direction_config_t config,
                           cuda_direction_config_t const *hausdorff_configs,
                           cudaStream_t stream) {
  if (!scene.batch)
    return;
  queued_hausdorff<<<dim3(1, job_blocks(scene.batch)), 128, 0, stream>>>(
      scene, queries, results, queue, hausdorff_configs);
  queued_queries<<<dim3(5, job_blocks(scene.batch)), 128, 0, stream>>>(
      scene, queries, results, queue, config);
  auto error = cudaGetLastError();
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace stacking_core::cuda_detail
