#pragma once
#include <cfloat>
#include <cuda_runtime.h>
#include <stacking_core/cuda/queries.hpp>

namespace stacking_core::cuda_detail {
// Supporting planes can prove separation without an optimal direction.
// input_scale accounts for body translations and local geometry bounds;
// witness magnitudes alone can hide cancellation in the support evaluation.
template <typename Result>
__device__ inline bool support_separated(Result const &q, float margin,
                                         float input_scale) {
  if ((q.status != cuda_query_status_e::success &&
       q.status != cuda_query_status_e::ill_conditioned) ||
      !isfinite(q.gap) || !isfinite(q.residual) || !isfinite(input_scale) ||
      input_scale < 0)
    return false;
  float projected = 0, norm2 = 0, scale = input_scale + fabsf(margin);
  for (int a = 0; a < 3; ++a) {
    float first = q.point_first[a], second = q.point_second[a], n = q.normal[a];
    if (!isfinite(first) || !isfinite(second) || !isfinite(n))
      return false;
    projected += (second - first) * n;
    norm2 += n * n;
    scale += fabsf(first) + fabsf(second);
  }
  if (!(norm2 > 0) || !isfinite(norm2))
    return false;
  float separation = projected / sqrtf(norm2);
  // Outward allowance for FP32 support, transforms and projected distance.
  // Near-margin pairs remain subject to the original convergence checks.
  float guard = 64 * FLT_EPSILON * scale;
  return isfinite(separation) && isfinite(guard) && separation > margin + guard;
}
} // namespace stacking_core::cuda_detail
