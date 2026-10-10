#pragma once
#include "../../cuda/bounds.cuh"
#include "../../cuda/queries.cuh"

namespace stacking_core::cuda_detail {
__device__ inline bounds_t query_geometry_bounds(scene_data_t const& scene, cuda_body_t const& body,
                                                 unsigned geometry) {
  cuda_geometry_t const& g = scene.models[body.model].geometries[geometry];
  return bounds(g.bounds, compose(body.frame_from_body, g.body_from_geometry));
}

// Whether a contact or ground query's gap may be within margin, from the
// outward-rounded FP32 bounds of its geometries in the job's bodies. False
// proves the gap larger than margin.
__device__ inline bool query_may_reach(scene_data_t const& scene, cuda_body_t const* bodies,
                                       cuda_query_t const& q, float margin) {
  bounds_t const first = query_geometry_bounds(scene, bodies[q.first], q.geometry_first);
  if (q.kind == cuda_query_kind_e::contact)
    return intersects(first, query_geometry_bounds(scene, bodies[q.second], q.geometry_second),
                      margin);
  if (first.kind != 1)
    return first.kind == 2;
  // The lowest point of the box along the plane normal.
  vec_t n = vec(q.direction[0], q.direction[1], q.direction[2]);
  float const length = norm(n);
  n = n * (1.f / length);
  float lowest = 0, magnitude = fabsf(q.bound / length);
  for (int i = 0; i < 3; ++i) {
    float const corner = n(i) > 0 ? first.min(i) : first.max(i);
    lowest += n(i) * corner;
    magnitude += fabsf(n(i) * corner);
  }
  return lowest - q.bound / length <= margin + 16 * FLT_EPSILON * magnitude;
}
} // namespace stacking_core::cuda_detail
