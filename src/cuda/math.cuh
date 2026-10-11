#pragma once
#include <cfloat>
#include <cmath>
#include <cuda_runtime.h>
#include <stacking_core/cuda/packed.hpp>

namespace stacking_core::cuda_detail {
template <int R, int C = 1> struct mat_t {
  float v[R * C] = {};
  __device__ float& operator()(int r, int c = 0) {
    return v[r * C + c];
  }
  __device__ float operator()(int r, int c = 0) const {
    return v[r * C + c];
  }
};
using vec_t = mat_t<3>;
using matrix_t = mat_t<3, 3>;
__device__ inline vec_t vec(float x, float y, float z) {
  return {{x, y, z}};
}
template <int R, int C> __device__ mat_t<R, C> operator+(mat_t<R, C> a, mat_t<R, C> b) {
  for (int i = 0; i < R * C; ++i)
    a.v[i] += b.v[i];
  return a;
}
template <int R, int C> __device__ mat_t<R, C> operator-(mat_t<R, C> a, mat_t<R, C> b) {
  for (int i = 0; i < R * C; ++i)
    a.v[i] -= b.v[i];
  return a;
}
template <int R, int C> __device__ mat_t<R, C> operator*(mat_t<R, C> a, float b) {
  for (int i = 0; i < R * C; ++i)
    a.v[i] *= b;
  return a;
}
template <int R, int C> __device__ mat_t<R, C> operator-(mat_t<R, C> a) {
  return a * -1.f;
}
// NVCC 13.0 miscompiles products whose operands are temporaries of 7x7 or
// larger mat_t: t * t * trans(t) is zero for the 7x7 identity t. Taking the
// operands by reference avoids that case but not every context, so large
// matrix kernels spell such products as loops.
template <int R, int C, int K>
__device__ mat_t<R, K> operator*(mat_t<R, C> const& a, mat_t<C, K> const& b) {
  mat_t<R, K> out;
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < K; ++c)
      for (int k = 0; k < C; ++k)
        out(r, c) += a(r, k) * b(k, c);
  return out;
}
template <int R, int C> __device__ mat_t<C, R> trans(mat_t<R, C> a) {
  mat_t<C, R> out;
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c)
      out(c, r) = a(r, c);
  return out;
}
template <int R, int C> __device__ bool finite(mat_t<R, C> const& a) {
  for (int i = 0; i < R * C; ++i)
    if (!isfinite(a.v[i]))
      return false;
  return true;
}
template <int R> __device__ float dot(mat_t<R> a, mat_t<R> b) {
  float v = 0;
  for (int i = 0; i < R; ++i)
    v += a(i) * b(i);
  return v;
}
template <int R> __device__ float norm(mat_t<R> a) {
  return sqrtf(dot(a, a));
}
template <int R> __device__ mat_t<R> unit(mat_t<R> a) {
  return a * (1.f / norm(a));
}
__device__ inline matrix_t identity() {
  return {{1, 0, 0, 0, 1, 0, 0, 0, 1}};
}
__device__ inline vec_t cross(vec_t a, vec_t b) {
  return vec(a(1) * b(2) - a(2) * b(1), a(2) * b(0) - a(0) * b(2),
             a(0) * b(1) - a(1) * b(0));
}
__device__ inline matrix_t skew(vec_t a) {
  return {{0, -a(2), a(1), a(2), 0, -a(0), -a(1), a(0), 0}};
}
__device__ inline vec_t position(cuda_pose_t const& p) {
  return vec(p.value[0], p.value[1], p.value[2]);
}
__device__ inline matrix_t rotation(cuda_pose_t const& p) {
  float x = p.value[3], y = p.value[4], z = p.value[5], w = p.value[6];
  return {{1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
           2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
           2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)}};
}
__device__ inline cuda_pose_t normalized_pose(cuda_pose_t p) {
  float n = sqrtf(p.value[3] * p.value[3] + p.value[4] * p.value[4] +
                  p.value[5] * p.value[5] + p.value[6] * p.value[6]);
  for (int i = 3; i < 7; ++i)
    p.value[i] /= n;
  return p;
}
__device__ inline cuda_pose_t compose(cuda_pose_t a, cuda_pose_t b) {
  a = normalized_pose(a);
  b = normalized_pose(b);
  auto center = position(a) + rotation(a) * position(b);
  auto qa = vec(a.value[3], a.value[4], a.value[5]),
       qb = vec(b.value[3], b.value[4], b.value[5]);
  auto q = qb * a.value[6] + qa * b.value[6] + cross(qa, qb);
  return normalized_pose({{center(0), center(1), center(2), q(0), q(1), q(2),
                           a.value[6] * b.value[6] - dot(qa, qb)}});
}
__device__ inline float warp_sum(float value) {
  for (int d = 16; d; d /= 2)
    value += __shfl_down_sync(0xffffffffu, value, d);
  return __shfl_sync(0xffffffffu, value, 0);
}
__device__ inline float warp_max(float value) {
  for (int d = 16; d; d /= 2)
    value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, d));
  return __shfl_sync(0xffffffffu, value, 0);
}
// The threads that run one task together: a whole warp (count 32), or one
// thread alone (count 1). Loops stride by count from id; reductions and
// syncs are no-ops for one thread.
struct warp_lane_t {
  int id = 0, count = 1;
  __device__ float sum(float value) const {
    return count == 1 ? value : warp_sum(value);
  }
  __device__ float max(float value) const {
    return count == 1 ? value : warp_max(value);
  }
  __device__ void sync() const {
    if (count > 1)
      __syncwarp();
  }
  __device__ bool leader() const {
    return id == 0;
  }
};
// Fixed scalar rows avoid dynamically indexed local arrays in pivoted LU.
struct factor_t {
  vec_t r0, r1, r2;
  int permutation = 0 | (1 << 2) | (2 << 4);
  bool valid = false;
};
__device__ inline float component(vec_t v, int i) {
  return i == 0 ? v(0) : (i == 1 ? v(1) : v(2));
}
__device__ inline factor_t factor3(matrix_t A) {
  factor_t f;
  f.r0 = vec(A(0, 0), A(0, 1), A(0, 2));
  f.r1 = vec(A(1, 0), A(1, 1), A(1, 2));
  f.r2 = vec(A(2, 0), A(2, 1), A(2, 2));
  float scale = 0;
  for (float v : A.v)
    scale = fmaxf(scale, fabsf(v));
  if (!finite(A) || scale == 0)
    return f;
  int p0 = 0, p1 = 1, p2 = 2;
  if (fabsf(f.r1(0)) > fabsf(f.r0(0))) {
    auto t = f.r0;
    f.r0 = f.r1;
    f.r1 = t;
    int p = p0;
    p0 = p1;
    p1 = p;
  }
  if (fabsf(f.r2(0)) > fabsf(f.r0(0))) {
    auto t = f.r0;
    f.r0 = f.r2;
    f.r2 = t;
    int p = p0;
    p0 = p2;
    p2 = p;
  }
  if (fabsf(f.r0(0)) <= FLT_EPSILON * scale)
    return f;
  f.r1(0) /= f.r0(0);
  f.r2(0) /= f.r0(0);
  f.r1(1) -= f.r1(0) * f.r0(1);
  f.r1(2) -= f.r1(0) * f.r0(2);
  f.r2(1) -= f.r2(0) * f.r0(1);
  f.r2(2) -= f.r2(0) * f.r0(2);
  if (fabsf(f.r2(1)) > fabsf(f.r1(1))) {
    auto t = f.r1;
    f.r1 = f.r2;
    f.r2 = t;
    int p = p1;
    p1 = p2;
    p2 = p;
  }
  if (fabsf(f.r1(1)) <= FLT_EPSILON * scale)
    return f;
  f.r2(1) /= f.r1(1);
  f.r2(2) -= f.r2(1) * f.r1(2);
  f.valid = fabsf(f.r2(2)) > FLT_EPSILON * scale;
  f.permutation = p0 | (p1 << 2) | (p2 << 4);
  return f;
}
__device__ inline vec_t solve_column(factor_t f, vec_t rhs) {
  float a = component(rhs, f.permutation & 3);
  float b = component(rhs, (f.permutation >> 2) & 3) - f.r1(0) * a;
  float c = component(rhs, (f.permutation >> 4) & 3) - f.r2(0) * a - f.r2(1) * b;
  c /= f.r2(2);
  b = (b - f.r1(2) * c) / f.r1(1);
  a = (a - f.r0(1) * b - f.r0(2) * c) / f.r0(0);
  return vec(a, b, c);
}
__device__ inline float broadcast(float v) {
  return __shfl_sync(0xffffffffu, v, 0);
}
__device__ inline int broadcast(int v) {
  return __shfl_sync(0xffffffffu, v, 0);
}
__device__ inline vec_t broadcast(vec_t v) {
  return vec(broadcast(v(0)), broadcast(v(1)), broadcast(v(2)));
}
__device__ inline factor_t broadcast(factor_t f) {
  f.r0 = broadcast(f.r0);
  f.r1 = broadcast(f.r1);
  f.r2 = broadcast(f.r2);
  f.permutation = broadcast(f.permutation);
  f.valid = broadcast(int(f.valid));
  return f;
}
// Like cuDSF's integer-exponent helper, without approximate fast-math powers.
__device__ inline float power_integer(float value, int exponent) {
  float result = 1;
  while (exponent) {
    if (exponent & 1)
      result *= value;
    value *= value;
    exponent >>= 1;
  }
  return result;
}
template <int N> struct step_t {
  mat_t<N> value;
  bool boundary = false;
};
// The FP32 form of truncated_conjugate_gradient.
template <int N>
__device__ step_t<N> tcg(mat_t<N> b, mat_t<N, N> H, float tol, float radius) {
  mat_t<N> v, r = b, p = r;
  float init = norm(r);
  if (init == 0)
    return {v, false};
  for (int i = 0; i < N + 50; ++i) {
    auto Hp = H * p;
    float curvature = dot(p, Hp), rr = dot(r, r);
    float a = curvature > 0 ? rr / curvature : 0;
    auto next = v + p * a;
    if (curvature <= 0 || norm(next) > radius) {
      float vp = dot(v, p), pp = dot(p, p);
      float t =
          (-vp + sqrtf(fmaxf(0.f, vp * vp + pp * (radius * radius - dot(v, v))))) / pp;
      return {v + p * t, true};
    }
    auto next_r = r - Hp * a;
    if (norm(next_r) < init * fminf(init, tol))
      return {next, false};
    p = next_r + p * (dot(next_r, next_r) / rr);
    v = next;
    r = next_r;
  }
  return {v, false};
}
__device__ inline mat_t<3, 2> tangent(vec_t n, bool hausdorff) {
  vec_t u;
  if (hausdorff)
    u = unit(cross(n, fabsf(n(0)) < 1 ? vec(1, 0, 0) : vec(0, 1, 0)));
  else if (fabsf(n(0)) > fabsf(n(2)) * 1e-12f || fabsf(n(1)) > fabsf(n(2)) * 1e-12f)
    u = unit(vec(-n(1), n(0), 0));
  else
    u = unit(vec(0, -n(2), n(1)));
  auto v = cross(n, u);
  if (!hausdorff)
    v = unit(v);
  mat_t<3, 2> out;
  for (int r = 0; r < 3; ++r) {
    out(r, 0) = u(r);
    out(r, 1) = v(r);
  }
  return out;
}
} // namespace stacking_core::cuda_detail
