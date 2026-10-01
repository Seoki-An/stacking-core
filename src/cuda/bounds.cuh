#pragma once
#include "math.cuh"
#include <math_constants.h>
namespace stacking_core::cuda_detail {
struct bounds_t {
  vec_t min, max;
  unsigned kind;
};
__device__ inline bounds_t bounds(cuda_bounds_t b, cuda_pose_t pose) {
  bounds_t out;
  out.kind = b.kind;
  if (b.kind != 1)
    return out;
  auto center =
      (vec(b.min[0], b.min[1], b.min[2]) + vec(b.max[0], b.max[1], b.max[2])) *
      .5f;
  auto extent =
      (vec(b.max[0], b.max[1], b.max[2]) - vec(b.min[0], b.min[1], b.min[2])) *
      .5f;
  auto R = rotation(normalized_pose(pose));
  auto c = position(pose) + R * center;
  for (float &v : R.v)
    v = fabsf(v);
  auto e = R * extent;
  auto abs_center = vec(fabsf(center(0)), fabsf(center(1)), fabsf(center(2)));
  auto magnitude = R * abs_center + e;
  // Outward rounding allowance for FP32 transforms: broad phase may keep extra
  // boundary pairs, but should not drop touching pairs due to quantization.
  for (int i = 0; i < 3; ++i) {
    float error =
        16 * FLT_EPSILON * (fabsf(c(i)) + fabsf(pose.value[i]) + magnitude(i));
    out.min(i) = nextafterf(c(i) - e(i) - error, -CUDART_INF_F);
    out.max(i) = nextafterf(c(i) + e(i) + error, CUDART_INF_F);
  }
  return out;
}
__device__ inline bool intersects(bounds_t a, bounds_t b, float margin) {
  if (!a.kind || !b.kind)
    return false;
  if (a.kind == 2 || b.kind == 2)
    return true;
  for (int i = 0; i < 3; ++i)
    if (a.min(i) > b.max(i) + margin || b.min(i) > a.max(i) + margin)
      return false;
  return true;
}
} // namespace stacking_core::cuda_detail
