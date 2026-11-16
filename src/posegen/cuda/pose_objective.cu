#include "../../cuda/math.cuh"
#include "posegen.cuh"
namespace stacking_core::cuda_detail {
namespace {
__device__ vec_t load3(float const *p) { return vec(p[0], p[1], p[2]); }
// Weight of force slot s's force terms. Active load cases take k_robust of
// it, a quarter each; the nominal keeps the rest, or all without cases.
__device__ float force_weight(pose_view_t const &v, int j, int s) {
  float k = v.jobs[j].config.k_robust;
  if (s)
    return k / robust_cases;
  bool robust = v.cases > 1 && v.force.jobs[v.scene.batch + j].status != 4;
  return robust ? 1 - k : 1.f;
}
// Grid z selects the force slot: the nominal solve, or a load case, which
// contributes only its force terms, weighted by k_robust.
__global__ void contacts(pose_view_t v) {
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32,
      c = blockIdx.x * 4 + warp, j = blockIdx.y, s = blockIdx.z;
  auto slot = s * v.scene.batch + j;
  auto &p = v.jobs[j];
  if (!p.ready || p.status || c >= p.contacts ||
      v.force.jobs[slot].status >= 3)
    return;
  float k_gap_c = s ? 0.f : p.config.k_gap_c, weight = force_weight(v, j, s);
  auto const &m = v.contacts[j * v.force.contact_capacity + c];
  auto const &edge = v.force.contacts[slot * v.force.contact_capacity + c];
  auto const &f = v.features[j * v.query_capacity + m.query];
  auto &out = v.contributions[slot * v.force.contact_capacity + c];
  if (!lane) {
    out.value = 0;
    out.gap = 0;
  }
  if (lane < 6)
    out.grad[lane] = 0;
  for (int k = lane; k < 36; k += 32)
    out.hess[k] = 0;
  if (m.first != p.candidate && m.second != p.candidate)
    return;
  int column = m.second < 0 ? 0 : 6;
  float gap_c = fminf(m.gap - p.config.eps_gap, 0.f),
        gap_comp = fmaxf(m.gap - p.config.eps_comp, 0.f);
  auto rep = vec(edge.representative[0], edge.representative[1], edge.representative[2]);
  float sq = dot(rep, rep);
  matrix_t R;
  for (int k = 0; k < 9; ++k)
    R.v[k] = m.rotation[k];
  auto force = R * rep, normal = load3(m.normal);
  auto tangent_force = force - normal * dot(normal, force);
  float denom = sqrtf(dot(tangent_force, tangent_force) +
                      p.config.force.eps * p.config.force.eps);
  __shared__ float torque[4][2][6][3];
  for (int k = lane; k < 36; k += 32)
    torque[warp][k / 18][(k % 18) / 3][k % 3] = 0;
  __syncwarp();
  if (lane < 6) {
    // Force terms only; the weight does not scale the penetration term.
    float grad = p.config.force.k_comp * sq * gap_comp * f.d_gap[column + lane];
    if (m.second >= 0) {
      vec_t dn = vec(f.d_normal[6 + lane], f.d_normal[12 + 6 + lane],
                     f.d_normal[24 + 6 + lane]);
      // The same smoothed-cone derivative as the CPU cone_pose_grad.
      grad -= edge.multiplier * (dot(normal, force) / denom + edge.friction) *
              dot(dn, force);
    }
    for (int side = 0; side < (m.second < 0 ? 1 : 2); ++side) {
      int node = side ? m.second : m.first;
      auto const &b = v.force.bodies[slot * v.force.body_capacity + node];
      if (b.boundary)
        continue;
      auto const *dp = side ? f.d_point_second : f.d_point_first;
      vec_t point_derivative = vec(dp[column + lane], dp[12 + column + lane],
                                   dp[24 + column + lane]);
      if (node == p.candidate && lane < 3)
        point_derivative(lane) -= 1;
      auto t = cross(point_derivative, force) *
               (m.second >= 0 && !side ? -1.f : 1.f);
      for (int k = 0; k < 3; ++k) {
        torque[warp][side][lane][k] = t(k);
        for (int r = 0; r < 6; ++r)
          grad += b.wrench[r] * p.config.force.wrench[6 * r + 3 + k] * t(k);
      }
    }
    out.grad[lane] = k_gap_c * gap_c * f.d_gap[column + lane] + weight * grad;
  }
  __syncwarp();
  for (int k = lane; k < 36; k += 32) {
    int a = k / 6, b = k % 6;
    float value = p.config.force.k_comp * sq * (gap_comp > 0) *
                  f.d_gap[column + a] * f.d_gap[column + b];
    for (int side = 0; side < (m.second < 0 ? 1 : 2); ++side)
      for (int r = 0; r < 3; ++r)
        for (int s = 0; s < 3; ++s)
          value += torque[warp][side][a][r] *
                   p.config.force.wrench[6 * (3 + r) + 3 + s] *
                   torque[warp][side][b][s];
    out.hess[k] = k_gap_c * (gap_c < 0) * f.d_gap[column + a] * f.d_gap[column + b] +
                  weight * value;
  }
  if (!lane) {
    out.value = .5f * k_gap_c * gap_c * gap_c;
    out.gap = fmaxf(-m.gap, 0.f);
  }
}
__device__ bool valid_feature(cuda_query_result_t const &f) {
  return f.status == cuda_query_status_e::success &&
         f.termination == cuda_termination_e::converged;
}
__device__ float box_derivative(cuda_query_result_t const &f, int face, int k) {
  return (face % 2 ? 1.f : -1.f) * f.d_point_first[(face / 2) * 12 + k];
}
__global__ void objective(pose_view_t v) {
  int j = blockIdx.x, lane = threadIdx.x;
  auto &p = v.jobs[j];
  if (!p.ready || p.status)
    return;
  auto const &force = v.force.jobs[j];
  if (force.status >= 3) {
    if (!lane)
      p.status = 4;
    return;
  }
  auto const *sb = v.scene_bodies + j * v.scene.body_capacity;
  auto const &pose = sb[p.candidate].frame_from_body;
  auto const *features = v.features + j * v.query_capacity;
  int extra = v.scene.geometry_capacity + 2 * v.pair_capacity;
  bool valid = true;
  for (int face = 0; face < 5; ++face)
    if (!valid_feature(features[extra + face])) {
      valid = false;
      if (!lane)
        p.failed_query = extra + face;
    }
  for (unsigned n = 0; n < v.scene.jobs[j].body_count; ++n)
    if ((sb[n].tags & 2) && p.config.k_target != 0) {
      auto const &f = features[extra + 5 + n];
      if (!(isfinite(f.gap) &&
            (f.gap + p.config.eps_target >= 0 || valid_feature(f)))) {
        valid = false;
        if (!lane)
          p.failed_query = extra + 5 + n;
      }
    }
  if (!valid) {
    if (!lane)
      p.status = 3;
    return;
  }
  if (!lane) {
    p.trial = {};
    p.trial.force = force;
  }
  __syncwarp();
  auto &out = p.trial;
  auto diff = trans(rotation(p.initial)) * rotation(pose);
  if (!lane) {
    out.value =
        force_weight(v, j, 0) * (force.c_feq + force.c_comp + force.c_reg) +
        p.config.k_potential * p.config.force.gravity * pose.value[2];
    for (int k = 0; k < 2; ++k) {
      float d = pose.value[k] - p.initial.value[k];
      out.value += .5f * p.config.k_xy * d * d;
    }
    out.value +=
        .5f * p.config.k_reg * (3 - diff(0, 0) - diff(1, 1) - diff(2, 2));
    out.value +=
        p.config.k_lower * (features[extra + 4].height + pose.value[2]);
    for (int face = 0; face < 4; ++face) {
      float gap = features[extra + face].gap;
      out.value += .5f * p.config.k_box * gap * gap;
    }
    for (unsigned n = 0; n < v.scene.jobs[j].body_count; ++n)
      if ((sb[n].tags & 2) && p.config.k_target != 0) {
        float gap =
            fminf(features[extra + 5 + n].gap + p.config.eps_target, 0.f);
        out.value += .5f * p.config.k_target * gap * gap;
      }
    for (int c = 0; c < p.contacts; ++c) {
      auto const &a = v.contributions[j * v.force.contact_capacity + c];
      out.value += a.value;
      out.c_gap += a.gap;
    }
  }
  if (lane < 6) {
    float grad =
        lane == 2 ? p.config.k_potential * p.config.force.gravity : 0;
    if (lane < 2)
      grad += p.config.k_xy * (pose.value[lane] - p.initial.value[lane]);
    if (lane >= 3) {
      auto skew_diff = diff - trans(diff);
      vec_t g = vec(-skew_diff(1, 2), skew_diff(0, 2), -skew_diff(0, 1));
      grad += .5f * p.config.k_reg * g(lane - 3) -
              p.config.k_lower * features[extra + 4].d_point_first[24 + lane];
    }
    for (int face = 0; face < 4; ++face) {
      auto const &f = features[extra + face];
      grad += p.config.k_box * f.gap * box_derivative(f, face, lane);
    }
    for (unsigned n = 0; n < v.scene.jobs[j].body_count; ++n)
      if ((sb[n].tags & 2) && p.config.k_target != 0) {
        auto const &f = features[extra + 5 + n];
        float gap = fminf(f.gap + p.config.eps_target, 0.f);
        if (gap < 0)
          grad += p.config.k_target * gap * f.d_gap[6 + lane];
      }
    for (int c = 0; c < p.contacts; ++c)
      grad += v.contributions[j * v.force.contact_capacity + c].grad[lane];
    out.grad[lane] = grad;
  }
  for (int k = lane; k < 36; k += 32) {
    int a = k / 6, b = k % 6;
    float h = a == b ? 1e-4f + (a < 2 ? p.config.k_xy : 0) : 0;
    for (int face = 0; face < 4; ++face) {
      auto const &f = features[extra + face];
      h += p.config.k_box * box_derivative(f, face, a) *
           box_derivative(f, face, b);
    }
    for (unsigned n = 0; n < v.scene.jobs[j].body_count; ++n)
      if ((sb[n].tags & 2) && p.config.k_target != 0) {
        auto const &f = features[extra + 5 + n];
        if (f.gap + p.config.eps_target < 0)
          h += p.config.k_target * f.d_gap[6 + a] * f.d_gap[6 + b];
      }
    for (int c = 0; c < p.contacts; ++c)
      h += v.contributions[j * v.force.contact_capacity + c].hess[k];
    out.hess[k] = h;
  }
  __syncwarp();
  // The minimum candidate gap is selected separately for each neighboring body.
  // Lanes scan strided contacts; the reduction keeps the earliest contact of
  // the smallest gap, which is the serial scan's choice.
  for (unsigned n = 0; n < v.scene.jobs[j].body_count; ++n) {
    int best = -1;
    float gap = INFINITY;
    for (int c = lane; c < p.contacts; c += 32) {
      auto const &m = v.contacts[j * v.force.contact_capacity + c];
      if (m.second == p.candidate && m.first == n && m.gap < gap) {
        best = c;
        gap = m.gap;
      }
    }
    for (int d = 16; d; d >>= 1) {
      float other_gap = __shfl_down_sync(0xffffffffu, gap, d);
      int other = __shfl_down_sync(0xffffffffu, best, d);
      if (other >= 0 && (best < 0 || other_gap < gap ||
                         (other_gap == gap && other < best))) {
        best = other;
        gap = other_gap;
      }
    }
    best = __shfl_sync(0xffffffffu, best, 0);
    gap = __shfl_sync(0xffffffffu, gap, 0);
    if (best < 0)
      continue;
    auto const &m = v.contacts[j * v.force.contact_capacity + best];
    auto const &f = features[m.query];
    if (!lane)
      out.value += .5f * p.config.k_gap * gap * gap;
    if (lane < 6)
      out.grad[lane] += p.config.k_gap * gap * f.d_gap[6 + lane];
    for (int k = lane; k < 36; k += 32)
      out.hess[k] += p.config.k_gap * f.d_gap[6 + k / 6] * f.d_gap[6 + k % 6];
  }
  __syncwarp();
  // Load cases come last so a nominal scene sums exactly as before.
  for (int s = 1; s < v.cases; ++s) {
    auto slot = s * v.scene.batch + j;
    auto const &load = v.force.jobs[slot];
    if (load.status >= 4)
      continue;
    if (load.status == 3) {
      if (!lane)
        p.status = 4;
      return;
    }
    if (!lane) {
      out.value += force_weight(v, j, s) * (load.c_feq + load.c_comp + load.c_reg);
      out.c_feq_robust = fmaxf(out.c_feq_robust, load.c_feq);
    }
    for (int c = 0; c < p.contacts; ++c) {
      auto const &a = v.contributions[slot * v.force.contact_capacity + c];
      if (lane < 6)
        out.grad[lane] += a.grad[lane];
      for (int k = lane; k < 36; k += 32)
        out.hess[k] += a.hess[k];
    }
  }
  __syncwarp();
  valid = isfinite(out.value) && isfinite(out.c_gap);
  if (lane < 6)
    valid &= isfinite(out.grad[lane]);
  for (int k = lane; k < 36; k += 32)
    valid &= isfinite(out.hess[k]);
  if (!__all_sync(0xffffffffu, valid) && !lane)
    p.status = 4;
}
} // namespace
void pose_objective(pose_view_t v, cudaStream_t stream) {
  contacts<<<dim3((v.force.contact_capacity + 3) / 4, v.scene.batch, v.cases),
             128, 0, stream>>>(v);
  objective<<<v.scene.batch, 32, 0, stream>>>(v);
}
} // namespace stacking_core::cuda_detail
