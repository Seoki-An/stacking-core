#pragma once
#include "math.cuh"
#include "storage.cuh"

namespace stacking_core::cuda_detail {
struct support_result_t {
  float h = 0;
  vec_t point;
  matrix_t dx;
  unsigned geometry = 0;
};
// Each lane keeps at most two nodes across a contact's direction iterations,
// following cuDSF_legacy's warp-local vertex ownership (extended to 64 nodes).
struct support_cache_t {
  vec_t nodes[2];
  cuda_pose_t pose;
  unsigned count = 0;
  int sharpness = 2;
  float threshold = 0;
};
__device__ inline support_cache_t
load_support(model_view_t model, cuda_geometry_t const& g, cuda_pose_t body) {
  support_cache_t cache;
  cache.pose = compose(body, g.body_from_geometry);
  cache.count = g.node_count;
  cache.sharpness = g.sharpness;
  cache.threshold = g.coefficient_threshold;
  unsigned lane = threadIdx.x & 31;
#pragma unroll
  for (int chunk = 0; chunk < 2; ++chunk) {
    unsigned i = lane + 32 * chunk;
    if (i < g.node_count) {
      unsigned j = g.node_offset + i;
      cache.nodes[chunk] = vec(model.node_x[j], model.node_y[j], model.node_z[j]);
    }
  }
  return cache;
}
template <bool Hessian = true>
__device__ inline support_result_t support(support_cache_t const& cache, vec_t dir) {
  auto R = rotation(cache.pose);
  auto local = trans(R) * dir;
  unsigned lane = threadIdx.x & 31;
  float a0 = fmaxf(0.f, dot(cache.nodes[0], local));
  float a1 = fmaxf(0.f, dot(cache.nodes[1], local));
  float max_a = warp_max(fmaxf(a0, a1));
  if (!isfinite(max_a)) {
    support_result_t invalid;
    invalid.h = nanf("");
    return invalid;
  }
  vec_t s;
  matrix_t H;
  float sum = 0, local_height = 0;
  if (isfinite(max_a) && max_a > 0) {
#pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk) {
      float a = (chunk == 0 ? a0 : a1) / max_a;
      bool active = lane + 32 * chunk < cache.count && a > cache.threshold;
      // Mask before accumulation: padded nodes must contribute zero at p=2.
      float w = power_integer(a, cache.sharpness - (Hessian ? 2 : 1));
      w = active ? w : 0.f;
      auto node = cache.nodes[chunk];
      if constexpr (Hessian)
        w *= a;
      s = s + node * w;
      sum += w * a;
    }
    sum = warp_sum(sum);
    s = vec(warp_sum(s(0)), warp_sum(s(1)), warp_sum(s(2)));
    if (isfinite(sum) && sum > 0) {
      float h = powf(sum, 1.f / cache.sharpness), scale = h / sum;
      local_height = max_a * h;
      s = s * scale;
      if constexpr (Hessian) {
        // Equivalent weighted covariance avoids cancellation between two large
        // outer products when a single support node dominates in FP32.
#pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk) {
          float a = (chunk == 0 ? a0 : a1) / max_a;
          bool active = lane + 32 * chunk < cache.count && a > cache.threshold;
          float w = power_integer(a, cache.sharpness - 2);
          w = active ? w : 0.f;
          auto u = cache.nodes[chunk] - s * (a / h);
          H(0, 0) += w * u(0) * u(0);
          H(0, 1) += w * u(0) * u(1);
          H(0, 2) += w * u(0) * u(2);
          H(1, 1) += w * u(1) * u(1);
          H(1, 2) += w * u(1) * u(2);
          H(2, 2) += w * u(2) * u(2);
        }
        H(0, 0) = warp_sum(H(0, 0));
        H(0, 1) = warp_sum(H(0, 1));
        H(0, 2) = warp_sum(H(0, 2));
        H(1, 1) = warp_sum(H(1, 1));
        H(1, 2) = warp_sum(H(1, 2));
        H(2, 2) = warp_sum(H(2, 2));
        H(1, 0) = H(0, 1);
        H(2, 0) = H(0, 2);
        H(2, 1) = H(1, 2);
        H = H * ((cache.sharpness - 1) * scale / max_a);
      }
    } else {
      s = {};
      H = {};
    }
  }
  support_result_t result;
  result.point = position(cache.pose) + R * s;
  result.h = local_height + dot(position(cache.pose), dir);
  if constexpr (Hessian)
    result.dx = R * H * trans(R);
  return result;
}
template <bool Hessian = true>
__device__ inline bool body_support(model_view_t model, cuda_body_t const& body,
                                    vec_t dir, support_result_t& result) {
  bool found = false;
  for (unsigned i = 0; i < body.geometry_count; ++i) {
    auto const& g = model.geometries[i];
    if (g.kind != cuda_geometry_e::dsf_vert)
      continue;
    auto candidate =
        support<Hessian>(load_support(model, g, body.frame_from_body), dir);
    candidate.geometry = i;
    if (!found || candidate.h > result.h) {
      result = candidate;
      found = true;
    }
  }
  return found;
}
// A single right-body pose column. The rotation includes the local center offset
// through point - body.position, without materializing a 3x6 matrix per thread.
__device__ inline vec_t support_column(support_result_t const& s, cuda_pose_t body,
                                       vec_t dir, int column) {
  if (column < 3)
    return vec(column == 0, column == 1, column == 2);
  auto axis = rotation(body) * vec(column == 3, column == 4, column == 5);
  return cross(axis, s.point - position(body)) + s.dx * cross(dir, axis);
}
__device__ inline vec_t body_center(model_view_t model, cuda_body_t const& body) {
  for (unsigned i = 0; i < body.geometry_count; ++i)
    if (model.geometries[i].kind == cuda_geometry_e::dsf_vert)
      return position(
          compose(body.frame_from_body, model.geometries[i].body_from_geometry));
  return position(body.frame_from_body);
}
} // namespace stacking_core::cuda_detail
