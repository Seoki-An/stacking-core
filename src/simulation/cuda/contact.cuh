#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
namespace stacking_core::cuda_detail {
// Complete elliptic integral E(k), parameterized by b/a=sqrt(1-k*k).
// AGM avoids a quadrature table and remains bounded at the degenerate ellipse.
__device__ inline float ellipse_integral(float ratio) {
  if (ratio < 1e-6f)
    return 1.f;
  float a = 1, b = ratio, sum = .5f * (1 - ratio * ratio), weight = 1;
  for (int i = 0; i < 20; ++i) {
    float c = .5f * (a - b);
    sum += weight * c * c;
    float next = .5f * (a + b);
    b = sqrtf(a * b);
    a = next;
    weight *= 2;
    if (fabsf(a - b) < 1e-7f * a)
      break;
  }
  return CUDART_PI_F / (2 * a) * (1 - sum);
}
__device__ inline float torsion_coefficient(float mu, float a, float b) {
  return a > 0 && mu > 0
             ? mu * 4 * a / (3 * CUDART_PI_F) * ellipse_integral(b / a)
             : 0;
}
__device__ inline void project_limit(float *v, float friction, float torsion,
                                     int max_iters, float tol,
                                     float ratio_thresh) {
  float normal = v[2];
  if (normal <= 0) {
    for (int i = 0; i < 4; ++i)
      v[i] = 0;
    return;
  }
  float tangent = hypotf(v[0], v[1]);
  if (friction == 0 || torsion == 0) {
    float limit = friction * normal;
    if (tangent > limit) {
      v[0] = limit * v[0] / tangent;
      v[1] = limit * v[1] / tangent;
    }
    v[3] = fminf(torsion * normal, fmaxf(-torsion * normal, v[3]));
    return;
  }
  float st = tangent / friction, sr = fabsf(v[3]) / torsion;
  if (hypotf(st, sr) <= normal)
    return;
  if (sr == 0) {
    v[0] = friction * normal * v[0] / tangent;
    v[1] = friction * normal * v[1] / tangent;
    v[3] = 0;
    return;
  }
  if (st == 0) {
    v[0] = v[1] = 0;
    v[3] = copysignf(torsion * normal, v[3]);
    return;
  }
  float angle = 0;
  if (torsion < friction * ratio_thresh)
    angle = st > normal ? 0 : acosf(st / normal);
  else if (friction < torsion * ratio_thresh)
    angle = sr > normal ? CUDART_PI_F * .5f : asinf(sr / normal);
  else {
    float ct = friction * friction * st, cr = torsion * torsion * sr;
    float cn = (friction * friction - torsion * torsion) * normal;
    float lower = 0, upper = CUDART_PI_F * .5f;
    angle = CUDART_PI_F * .25f;
    for (int i = 0; i < max_iters; ++i) {
      float sn = sinf(angle), cs = cosf(angle);
      float residual = ct * sn - cr * cs - cn * sn * cs;
      if (residual > 0)
        upper = angle;
      else
        lower = angle;
      float derivative = ct * cs + cr * sn - cn * (cs * cs - sn * sn);
      float next = .5f * (lower + upper);
      if (derivative > 0) {
        float newton = angle - residual / derivative;
        if (isfinite(newton) && newton > lower && newton < upper)
          next = newton;
      }
      bool done = fabsf(next - angle) <= tol;
      angle = next;
      if (done)
        break;
    }
  }
  float scale = friction * normal * cosf(angle) / tangent;
  v[0] *= scale;
  v[1] *= scale;
  v[3] = copysignf(torsion * normal * sinf(angle), v[3]);
}
} // namespace stacking_core::cuda_detail
