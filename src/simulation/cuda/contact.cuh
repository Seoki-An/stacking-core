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
// Euclidean projection of m onto (m0 / l0)^2 + (m1 / l1)^2 <= 1, as in the
// CPU limit_surface_6d: l^2 * m / (l^2 + kappa), with kappa the root of
// h = F^(-1/2) = 1 found by the same bounded, safeguarded Newton iteration.
__device__ inline void project_moment(float *m, float l0, float l1,
                                      int max_iters, float tol) {
  if (l0 == 0 || l1 == 0) {
    m[0] = fminf(l0, fmaxf(-l0, m[0]));
    m[1] = fminf(l1, fmaxf(-l1, m[1]));
    return;
  }
  float s0 = m[0] / l0, s1 = m[1] / l1;
  if (s0 * s0 + s1 * s1 <= 1)
    return;
  float q0 = l0 * l0, q1 = l1 * l1;
  float w0 = q0 * m[0] * m[0], w1 = q1 * m[1] * m[1];
  float lower = fmaxf(0, fmaxf(l0 * fabsf(m[0]) - q0, l1 * fabsf(m[1]) - q1));
  float upper = fmaxf(lower, sqrtf(w0 + w1) - fminf(q0, q1));
  float kappa = lower;
  for (int i = 0; i < max_iters; ++i) {
    float inv0 = 1 / (q0 + kappa), inv1 = 1 / (q1 + kappa);
    float sum2 = w0 * inv0 * inv0 + w1 * inv1 * inv1;
    float sum3 = w0 * inv0 * inv0 * inv0 + w1 * inv1 * inv1 * inv1;
    float h = rsqrtf(sum2);
    if (h < 1)
      lower = kappa;
    else
      upper = kappa;
    float next = .5f * (lower + upper);
    float newton = kappa - (h - 1) / (h * h * h * sum3);
    if (isfinite(newton) && newton > lower && newton < upper)
      next = newton;
    bool done = fabsf(next - kappa) <= tol * (kappa + fminf(q0, q1));
    kappa = next;
    if (done)
      break;
  }
  m[0] = q0 * m[0] / (q0 + kappa);
  m[1] = q1 * m[1] / (q1 + kappa);
}
// (tangent, tangent, normal, torsion, moment_first, moment_second): the 4D
// limit surface, then the tipping moments with the center of pressure kept
// inside the patch. A moment about the first axis is bounded by the second
// semi-axis, and vice versa.
__device__ inline void project_limit_6d(float *v, float friction,
                                        float torsion, float semi_first,
                                        float semi_second, int max_iters,
                                        float tol, float ratio_thresh) {
  float normal = v[2];
  project_limit(v, friction, torsion, max_iters, tol, ratio_thresh);
  if (normal <= 0) {
    v[4] = v[5] = 0;
    return;
  }
  project_moment(v + 4, normal * semi_second, normal * semi_first, max_iters,
                 tol);
}
} // namespace stacking_core::cuda_detail
