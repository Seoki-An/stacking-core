#include "../../cuda/math.cuh"
#include "posegen.cuh"
#include <cub/block/block_scan.cuh>
namespace stacking_core::cuda_detail {
namespace {
__device__ cuda_pose_t exp_pose(vec_t omega) {
  float angle = norm(omega),
        scale = angle > 1e-8f ? sinf(.5f * angle) / angle : .5f;
  return {{0, 0, 0, scale * omega(0), scale * omega(1), scale * omega(2),
           cosf(.5f * angle)}};
}
__global__ void step(pose_view_t v) {
  int j = blockIdx.x, lane = threadIdx.x;
  auto &p = v.jobs[j];
  if (!p.ready || p.status)
    return;
  float g = lane < 6 ? p.current.grad[lane] : 0;
  float init = sqrtf(warp_sum(g * g));
  if (init < p.config.tr_tol || p.delta < p.config.tr_tol) {
    if (!lane)
      p.status = 1;
    return;
  }
  if (p.iters >= p.config.max_iters) {
    if (!lane)
      p.status = 2;
    return;
  }
  float x = 0, r = -g, d = r;
  bool boundary = false, valid = true;
  for (int iter = 0; iter < 56; ++iter) {
    float hp = 0;
    for (int k = 0; k < 6; ++k) {
      float dk = __shfl_sync(0xffffffffu, d, k);
      if (lane < 6)
        hp += p.approximate_hess[6 * lane + k] * dk;
    }
    float curvature = warp_sum(d * hp), rr = warp_sum(r * r);
    float a = curvature > 0 ? rr / curvature : 0;
    float next = x + a * d, nn = warp_sum(next * next);
    if (curvature <= 0 || sqrtf(nn) > p.delta) {
      float xp = warp_sum(x * d), pp = warp_sum(d * d), xx = warp_sum(x * x);
      float t =
          (-xp + sqrtf(fmaxf(0.f, xp * xp + pp * (p.delta * p.delta - xx)))) /
          pp;
      x += t * d;
      boundary = true;
      break;
    }
    float next_r = r - a * hp, nr = warp_sum(next_r * next_r);
    x = next;
    if (sqrtf(nr) < init * fminf(init, p.config.tr_eps))
      break;
    d = next_r + (nr / rr) * d;
    r = next_r;
  }
  valid = __all_sync(0xffffffffu, isfinite(x));
  if (!valid) {
    if (!lane)
      p.status = 4;
    return;
  }
  if (lane < 6)
    p.step[lane] = x;
  __syncwarp();
  if (!lane) {
    p.step_boundary = boundary;
    ++p.iters;
    auto next = compose(p.accepted_pose,
                        exp_pose(vec(p.step[3], p.step[4], p.step[5])));
    for (int k = 0; k < 3; ++k)
      next.value[k] = p.accepted_pose.value[k] + p.step[k];
    bool changed = false;
    for (int k = 0; k < 7; ++k)
      changed |= next.value[k] != p.accepted_pose.value[k];
    // No silent tolerance relaxation when a requested step is below FP32 pose
    // resolution.
    if (!changed) {
      p.status = 7;
      return;
    }
    v.scene_bodies[j * v.scene.body_capacity + p.candidate].frame_from_body =
        next;
  }
}
__global__ void accept(pose_view_t v) {
  int j = blockIdx.x, lane = threadIdx.x;
  auto &p = v.jobs[j];
  if (!p.ready)
    return;
  // An unresolved trial feature cannot supply derivatives. Reject the trial
  // and try a smaller radius, retaining the complete last accepted result.
  // An invalid initial evaluation, or exhausted retries, remains a failure.
  if (p.status == 3 && p.valid && p.rejected_geometry_eval != p.evals) {
    if (!lane) {
      p.rejected_geometry_eval = p.evals;
      ++p.geometry_rejections;
      p.delta *= p.config.delta_reduce;
      p.contacts = 0;
      v.scene_bodies[j * v.scene.body_capacity + p.candidate].frame_from_body =
          p.accepted_pose;
      if (p.delta >= p.config.tr_tol && p.iters < p.config.max_iters) {
        p.status = 0;
        p.failed_query = -1;
      }
    }
    return;
  }
  if (p.status)
    return;
  bool initial = !p.valid, accepted = initial;
  float rho = 0;
  __shared__ float T[36], tmp[36], H[36], y[6], ty[6], hs[6], ths[6];
  if (!initial) {
    float s = lane < 6 ? p.step[lane] : 0, h = 0;
    if (lane < 6)
      for (int k = 0; k < 6; ++k)
        h += p.approximate_hess[6 * lane + k] * p.step[k];
    float pred = -(warp_sum(lane < 6 ? p.current.grad[lane] * s : 0) +
                   .5f * warp_sum(s * h));
    rho = (p.current.value - p.trial.value) / pred;
    accepted = rho > p.config.improvement || isnan(rho);
    if (accepted) {
      auto R = rotation(
          exp_pose(vec(-.5f * p.step[3], -.5f * p.step[4], -.5f * p.step[5])));
      for (int k = lane; k < 36; k += 32)
        T[k] = k / 6 < 3 && k % 6 < 3 ? R(k / 6, k % 6) : float(k / 6 == k % 6);
      __syncwarp();
      if (lane < 6) {
        float yi = -p.current.grad[lane];
        for (int k = 0; k < 6; ++k)
          yi += T[6 * k + lane] * p.trial.grad[k];
        y[lane] = yi;
        hs[lane] = h;
      }
      __syncwarp();
      float ys = warp_sum(lane < 6 ? y[lane] * s : 0), shs = warp_sum(s * h);
      if (fabsf(ys) < 1e-8f) {
        for (int k = lane; k < 36; k += 32)
          H[k] = p.current.hess[k];
      } else {
        if (lane < 6) {
          float a = 0, b = 0;
          for (int k = 0; k < 6; ++k) {
            a += T[6 * lane + k] * y[k];
            b += T[6 * lane + k] * hs[k];
          }
          ty[lane] = a;
          ths[lane] = b;
        }
        for (int k = lane; k < 36; k += 32) {
          float a = 0;
          for (int i = 0; i < 6; ++i)
            a += T[6 * (k / 6) + i] * p.approximate_hess[6 * i + k % 6];
          tmp[k] = a;
        }
        __syncwarp();
        for (int k = lane; k < 36; k += 32) {
          float a = 0;
          for (int i = 0; i < 6; ++i)
            a += tmp[6 * (k / 6) + i] * T[6 * (k % 6) + i];
          H[k] = a + ty[k / 6] * ty[k % 6] / ys - ths[k / 6] * ths[k % 6] / shs;
        }
      }
      __syncwarp();
      bool finite_h = true;
      for (int k = lane; k < 36; k += 32)
        finite_h &= isfinite(H[k]);
      if (!__all_sync(0xffffffffu, finite_h)) {
        if (!lane)
          p.status = 4;
        return;
      }
      for (int k = lane; k < 36; k += 32)
        p.approximate_hess[k] = H[k];
    }
  } else {
    for (int k = lane; k < 36; k += 32)
      p.approximate_hess[k] = p.trial.hess[k];
  }
  __syncwarp();
  if (accepted) {
    if (!lane) {
      p.current = p.trial;
      p.valid = 1;
      p.accepted_pose = v.scene_bodies[j * v.scene.body_capacity + p.candidate]
                            .frame_from_body;
      p.accepted += !initial;
      v.accepted_counts[j] = p.contacts;
    }
    for (unsigned k = lane; k < 6 * v.scene.jobs[j].body_count; k += 32)
      v.accepted_wrenches[(j * v.scene.body_capacity + k / 6) * 6 + k % 6] =
          v.force.bodies[j * v.force.body_capacity + k / 6].wrench[k % 6];
    for (int c = lane; c < p.contacts; c += 32) {
      auto const &m = v.contacts[j * v.force.contact_capacity + c];
      auto const &e = v.force.contacts[j * v.force.contact_capacity + c];
      auto &out = v.accepted_contacts[j * v.force.contact_capacity + c];
      out = {};
      out.first = m.first;
      out.second = m.second;
      out.gap = m.gap;
      matrix_t R;
      for (int k = 0; k < 9; ++k)
        R.v[k] = m.rotation[k];
      for (int k = 0; k < 3; ++k)
        out.normal[k] = m.normal[k];
      for (int side = 0; side < (m.second < 0 ? 1 : 2); ++side) {
        auto const &inc = v.force.incidences[j * v.force.incidence_capacity +
                                             (side ? e.second : e.first)];
        auto force = R * vec(inc.force[0], inc.force[1], inc.force[2]);
        for (int k = 0; k < 3; ++k) {
          out.point[side][k] = m.point[side][k];
          out.force[side][k] = (side ? -1.f : 1.f) * force(k);
        }
      }
    }
  }
  __syncwarp();
  if (!lane) {
    if (!initial) {
      if (rho < p.config.lower)
        p.delta *= p.config.delta_reduce;
      else if (rho > p.config.upper && p.step_boundary)
        p.delta = fminf(p.config.delta_max, p.delta * p.config.delta_expand);
    }
    v.scene_bodies[j * v.scene.body_capacity + p.candidate].frame_from_body =
        p.accepted_pose;
  }
}
} // namespace
void pose_step(pose_view_t v, cudaStream_t stream) {
  step<<<v.scene.batch, 32, 0, stream>>>(v);
}
void pose_accept(pose_view_t v, cudaStream_t stream) {
  accept<<<v.scene.batch, 32, 0, stream>>>(v);
}
} // namespace stacking_core::cuda_detail

namespace stacking_core::cuda_detail {
namespace {
__global__ void progress(pose_view_t v, unsigned *flags) {
  // Stable scene order avoids scattering adjacent work across scene buffers.
  // One block scans tiles; the final barrier also protects scan scratch reuse.
  using Scan = cub::BlockScan<unsigned, 128>;
  __shared__ Scan::TempStorage scratch;
  unsigned count = 0, pose_active = 0;
  for (unsigned base = 0; base < v.force.batch; base += 128) {
    unsigned j = base + threadIdx.x;
    unsigned active = j < v.force.batch && v.force.jobs[j].status == 0;
    unsigned offset, total;
    Scan(scratch).ExclusiveSum(active, offset, total);
    if (active)
      v.force.active_jobs[count + offset] = j;
    count += total;
    pose_active |= __syncthreads_or(
        j < v.scene.batch && v.jobs[j].status == 0 &&
        (v.jobs[j].phase || v.jobs[j].evals < v.max_evals));
  }
  if (threadIdx.x == 0) {
    flags[0] = pose_active | (count ? 2u : 0u);
    flags[1] = count;
  }
}
} // namespace
void pose_progress(pose_view_t v, unsigned *flags, cudaStream_t stream) {
  progress<<<1, 128, 0, stream>>>(v, flags);
}
} // namespace stacking_core::cuda_detail
