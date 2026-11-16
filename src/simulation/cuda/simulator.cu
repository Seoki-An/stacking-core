#include "../../cuda/bounds.cuh"
#include "../../cuda/support.cuh"
#include "contact.cuh"
#include "separation.cuh"
#include "simulator.cuh"
#include <cfloat>
#include <climits>
#include <cub/block/block_scan.cuh>

namespace stacking_core::cuda_detail {
namespace {
__device__ vec_t load(float const *p) { return vec(p[0], p[1], p[2]); }
__device__ void store(float *p, vec_t v) {
  for (int a = 0; a < 3; ++a)
    p[a] = v(a);
}
__device__ matrix_t inertia(cuda_model_t const &m) {
  matrix_t I;
  for (int a = 0; a < 9; ++a)
    I.v[a] = m.inertia[a];
  auto R = rotation(m.body_from_inertial);
  return R * I * trans(R);
}
// Evaluate the Python robustness metric in FP64, from the same FP32 body
// sample. Do not reuse the structural metric: its angular frame and arithmetic
// are different. No change is made to physical integration or its precision.
__device__ double robustness_energy(cuda_body_t const &body,
                                    simulation_body_state_t const &state) {
  double q[4];
  for (int i = 0; i < 4; ++i)
    q[i] = body.frame_from_body.value[i + 3];
  // Host snapshot, pose construction, then quaternion_matrix normalization.
  for (int repeat = 0; repeat < 3; ++repeat) {
    double norm = sqrt((q[0]*q[0] + q[1]*q[1]) + (q[2]*q[2] + q[3]*q[3]));
    for (double &value : q)
      value /= norm;
  }
  double x=q[0], y=q[1], z=q[2], w=q[3];
  double R[9] = {1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                 2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                 2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)};
  double angular[3] = {}, linear_squared = 0;
  for (int a = 0; a < 3; ++a) {
    linear_squared += double(body.linear[a]) * body.linear[a];
    for (int b = 0; b < 3; ++b)
      angular[a] += R[3*b+a] * body.angular[b];
  }
  double rotational = 0;
  for (int col = 0; col < 3; ++col) {
    double product = 0;
    for (int row = 0; row < 3; ++row)
      product += angular[row] * state.inertia[3*row+col];
    rotational += product * angular[col];
  }
  return (state.mass * linear_squared + rotational) / state.mass;
}
__global__ void begin(simulation_view_t v) {
  auto j = blockIdx.x;
  auto &progress = v.progress[j];
  if (!v.phases[j].enabled || v.scene.jobs[j].status != cuda_status_e::ready ||
      progress.status >= 3)
    return;
  auto phase = v.phases[j];
  if (threadIdx.x == 0) {
    if (!phase.continue_previous) {
      progress = {};
      v.constraints.jobs[j] = {};
      v.constraints.jobs[j].status = 1;
    } else {
      progress.status = 0;
      progress.steps = 0;
      progress.samples = 0;
      progress.unconverged_steps = 0;
      if (phase.quiet_steps && progress.quiet_steps >= phase.quiet_steps &&
          progress.elapsed_steps > phase.min_steps)
        progress.status = 2;
    }
    if (!phase.steps)
      progress.status = 1;
  }
  for (int n = threadIdx.x; n < v.scene.jobs[j].body_count; n += blockDim.x) {
    auto &body = v.bodies[j * v.scene.body_capacity + n];
    auto &state = v.body_state[j * v.scene.body_capacity + n];
    if (state.mobility >= 0)
      body.mobility = state.mobility;
    if (phase.reset_motion)
      for (int a = 0; a < 3; ++a)
        body.linear[a] = body.angular[a] = 0;
    if (!phase.continue_previous)
      v.motion_integrals[j * v.scene.body_capacity + n] = 0;
  }
  for (int k = threadIdx.x; k < v.pair_counts[j]; k += blockDim.x) {
    if (!phase.continue_previous) {
      v.warm[j * v.pair_capacity + k] = {};
      v.features[j * v.pair_capacity + k] = {};
      v.query_results[j * v.pair_capacity + k] = {};
    }
  }
}
__global__ void dynamics(simulation_view_t v) {
  auto j = blockIdx.x;
  // Reset even for stopped jobs, whose previous queue must not be replayed.
  if (threadIdx.x < 3)
    v.query_queue.counts[3 * j + threadIdx.x] = 0;
  auto &job = v.constraints.jobs[j];
  if (v.progress[j].status || v.scene.jobs[j].status != cuda_status_e::ready ||
      job.pending) {
    return;
  }
  auto cfg = v.phases[j].config;
  if (threadIdx.x == 0) {
    float old_beta = job.beta;
    job = {};
    job.status = 0;
    job.config = cfg.solver;
    job.dim = cfg.dim;
    job.projection_iters = cfg.projection_iters;
    job.projection_tol = cfg.projection_tol;
    job.friction_ratio = cfg.friction_ratio;
    job.bodies = v.scene.jobs[j].body_count;
    job.beta = v.progress[j].elapsed_steps ? old_beta : cfg.beta_init;
    job.warm_beta = v.progress[j].elapsed_steps ? old_beta : 0;
    float mass = 0;
    int count = 0;
    for (int n = 0; n < job.bodies; ++n) {
      auto const &b = v.bodies[j * v.scene.body_capacity + n];
      if (b.mobility == 2) {
        mass += v.scene.models[b.model].model->mass;
        ++count;
      }
    }
    job.scale_reference =
        cfg.scale_reference * fmaxf(1.f, count ? mass / count : 1.f);
  }
  __syncthreads();
  unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int n = warp; n < job.bodies; n += 4) {
    auto const &body = v.bodies[j * v.scene.body_capacity + n];
    // Compute each instance once per timestep, retaining the original
    // transform arithmetic and outward-rounded bounds.
    auto model = v.scene.models[body.model];
    for (unsigned g = lane; g < body.geometry_count; g += 32) {
      auto const &local = model.geometries[g];
      auto &world =
          v.geometry[j * v.scene.geometry_capacity + body.geometry_offset + g];
      world.pose = compose(body.frame_from_body, local.body_from_geometry);
      auto box = bounds(local.bounds, world.pose);
      world.bounds.kind = box.kind;
      if (box.kind == 1)
        for (int a = 0; a < 3; ++a) {
          world.bounds.min[a] = box.min(a);
          world.bounds.max[a] = box.max(a);
        }
    }
    auto &b = v.constraints.bodies[j * v.constraints.body_capacity + n];
    auto const &m = *v.scene.models[body.model].model;
    auto A = -(rotation(body.frame_from_body) *
               skew(position(m.body_from_inertial)));
    auto I = inertia(m);
    for (int k = lane; k < 36; k += 32) {
      int r = k / 6, c = k % 6;
      float value = 0;
      if (body.mobility != 2)
        value = r == c;
      else if (r < 3 && c < 3)
        value = r == c ? m.mass : 0;
      else if (r < 3)
        value = m.mass * A(r, c - 3);
      else if (c < 3)
        value = m.mass * A(c, r - 3);
      else {
        value = I(r - 3, c - 3);
        for (int a = 0; a < 3; ++a)
          value += m.mass * A(a, r - 3) * A(a, c - 3);
      }
      b.mass[k] = value;
    }
    __syncwarp();
    if (lane < 6) {
      float value = 0;
      if (body.mobility == 2) {
        for (int a = 0; a < 6; ++a)
          value += b.mass[6 * lane + a] *
                   (a < 3 ? body.linear[a] : body.angular[a - 3]);
        auto const& state = v.body_state[j * v.scene.body_capacity + n];
        bool const pushing = v.progress[j].steps < state.external_force_steps;
        float force = lane < 3 ? m.mass * cfg.gravity[lane] +
            (pushing ? state.external_force[lane] : 0.f) : 0;
        if (lane >= 3)
          for (int a = 0; a < 3; ++a)
            force += A(a, lane - 3) * (m.mass * cfg.gravity[a] +
                (pushing ? state.external_force[a] : 0.f));
        value += cfg.dt * force;
      }
      b.momentum[lane] = value;
      b.velocity[lane] = 0;
    }
    __syncwarp();
    if (body.mobility == 2)
      for (int k = lane; k < 36; k += 32) {
        int r = k / 6, c = k % 6;
        b.mass[k] *= 1 + cfg.dt * cfg.linear_damping;
        if (r >= 3 && c >= 3)
          b.mass[k] += cfg.dt * (cfg.angular_damping - cfg.linear_damping) * I(r - 3, c - 3);
      }
    if (lane == 0)
      b.count = b.offset = 0;
    __syncwarp();
  }
}
// Separation of convex supports along any unit direction bounds their distance
// from below. A pair it proves beyond the margin would be discarded after a
// full query, so the query can be skipped without changing any contact. The
// guard is the FP32 allowance of support_separated.
__device__ bool beyond_margin(model_view_t m1, cuda_geometry_t const &g1,
                              cuda_body_t b1, model_view_t m2,
                              cuda_geometry_t const &g2, cuda_body_t b2,
                              vec_t dir, float margin) {
  float scale = fabsf(margin);
  for (int a = 0; a < 3; ++a)
    scale += fabsf(b1.frame_from_body.value[a]) +
             fabsf(b2.frame_from_body.value[a]) +
             fabsf(g1.body_from_geometry.value[a]) +
             fabsf(g2.body_from_geometry.value[a]) + fabsf(g1.bounds.min[a]) +
             fabsf(g1.bounds.max[a]) + fabsf(g2.bounds.min[a]) +
             fabsf(g2.bounds.max[a]);
  // Local to the first body, as in the contact query.
  for (int a = 0; a < 3; ++a) {
    b2.frame_from_body.value[a] -= b1.frame_from_body.value[a];
    b1.frame_from_body.value[a] = 0;
  }
  auto p1 = support(load_support(m1, g1, b1.frame_from_body), dir).point;
  auto p2 = support(load_support(m2, g2, b2.frame_from_body), -dir).point;
  for (int a = 0; a < 3; ++a)
    scale += fabsf(p1(a)) + fabsf(p2(a));
  float separation = dot(dir, p2 - p1);
  float guard = 64 * FLT_EPSILON * scale;
  return isfinite(separation) && isfinite(guard) && separation > margin + guard;
}
__device__ bool pair_ready(simulation_view_t v, std::size_t j, std::size_t k) {
  return v.phases[j].enabled && !v.progress[j].status &&
         v.scene.jobs[j].status == cuda_status_e::ready &&
         !v.constraints.jobs[j].pending && k < v.pair_counts[j];
}
__device__ void pair_bounds(simulation_view_t v, std::size_t j, cuda_query_t q,
                            cuda_body_t const &b1, cuda_body_t const &b2,
                            bounds_t &bounds1, bounds_t &bounds2) {
  auto const &a = v.geometry[j * v.scene.geometry_capacity + b1.geometry_offset +
                             q.geometry_first].bounds;
  auto const &b = v.geometry[j * v.scene.geometry_capacity + b2.geometry_offset +
                             q.geometry_second].bounds;
  bounds1.kind = a.kind;
  bounds2.kind = b.kind;
  if (a.kind == 1) {
    bounds1.min = load(a.min);
    bounds1.max = load(a.max);
  }
  if (b.kind == 1) {
    bounds2.min = load(b.min);
    bounds2.max = load(b.max);
  }
}
// One thread per pair slot: reset the slot and keep pairs whose bounds meet.
__device__ bool screen_feature(simulation_view_t v, std::size_t index) {
  auto j = index / v.pair_capacity, k = index % v.pair_capacity;
  v.query_active[index] = 0;
  if (!pair_ready(v, j, k))
    return false;
  v.features[index].active = 0;
  v.features[index].contact = -1;
  auto q = v.queries[index];
  auto const &b1 = v.bodies[j * v.scene.body_capacity + q.first];
  auto const &b2 = v.bodies[j * v.scene.body_capacity + q.second];
  if (b1.mobility != 2 && b2.mobility != 2)
    return false;
  bounds_t bounds1, bounds2;
  pair_bounds(v, j, q, b1, b2, bounds1, bounds2);
  return intersects(bounds1, bounds2, v.phases[j].config.margin);
}
// One warp evaluates a screened pair's support feature.
__device__ void evaluate_feature(simulation_view_t v, std::size_t index) {
  auto j = index / v.pair_capacity, k = index % v.pair_capacity;
  unsigned lane = threadIdx.x % 32;
  auto q = v.queries[index];
  auto const &b1 = v.bodies[j * v.scene.body_capacity + q.first];
  auto const &b2 = v.bodies[j * v.scene.body_capacity + q.second];
  auto m1 = v.scene.models[b1.model], m2 = v.scene.models[b2.model];
  auto const &g1 = m1.geometries[q.geometry_first];
  auto const &g2 = m2.geometries[q.geometry_second];
  auto cfg = v.phases[j].config;
  bounds_t bounds1, bounds2;
  pair_bounds(v, j, q, b1, b2, bounds1, bounds2);
  if (g1.kind == cuda_geometry_e::dsf_vert &&
      g2.kind == cuda_geometry_e::dsf_vert) {
    // The slot keeps the normal of its last full query, a tight direction
    // for bodies that moved little since.
    auto dir = load(v.query_results[index].normal);
    if (finite(dir) && norm(dir) > .5f &&
        beyond_margin(m1, g1, b1, m2, g2, b2, unit(dir), cfg.margin))
      return;
    if (lane == 0) {
      v.query_active[index] = 1;
      v.features[index].active = 1;
      auto slot = atomicAdd(v.query_queue.counts + 3 * j + 1, 1u);
      v.query_queue.indices[j * v.pair_capacity + slot] = k;
    }
    return;
  }
  bool first_plane = g1.kind == cuda_geometry_e::plane;
  auto const &plane = first_plane ? g1 : g2;
  auto const &plane_body = first_plane ? b1 : b2;
  auto const &dsf = first_plane ? g2 : g1;
  auto const &dsf_body = first_plane ? b2 : b1;
  auto pose = v.geometry[j * v.scene.geometry_capacity + plane_body.geometry_offset +
                         (first_plane ? q.geometry_first : q.geometry_second)].pose;
  auto normal = rotation(pose) * vec(0, 0, 1);
  auto other = first_plane ? bounds2 : bounds1;
  if (other.kind == 1) {
    auto center = (other.min + other.max) * .5f,
         extent = (other.max - other.min) * .5f;
    float radius = fabsf(normal(0)) * extent(0) + fabsf(normal(1)) * extent(1) +
                   fabsf(normal(2)) * extent(2);
    if (dot(normal, center - position(pose)) > radius + cfg.margin)
      return;
  }
  auto s = support(
      load_support(first_plane ? m2 : m1, dsf, dsf_body.frame_from_body),
      -normal);
  float gap = dot(normal, s.point - position(pose));
  if (lane == 0) {
    auto &f = v.features[index];
    f.active = 1;
    f.gap = gap;
    store(f.normal, first_plane ? normal : -normal);
    store(f.first, first_plane ? s.point - normal * gap : s.point);
    store(f.second, first_plane ? s.point : s.point - normal * gap);
  }
}
// Most slots are empty, inactive or far apart: screen them a thread each and
// compact the rest, so every warp evaluates an equal share of the survivors.
// The list order varies between runs, but each evaluation writes only its slot.
__global__ void screen_features(simulation_view_t v) {
  auto index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < v.scene.batch * v.pair_capacity && screen_feature(v, index))
    v.pair_list[atomicAdd(v.pair_list_count, 1u)] = index;
}
__global__ void features(simulation_view_t v) {
  auto warps = std::size_t(gridDim.x) * blockDim.x / 32;
  for (auto w = (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
       w < *v.pair_list_count; w += warps)
    evaluate_feature(v, v.pair_list[w]);
}
__device__ mat_t<2, 2> curvature(model_view_t model, cuda_geometry_t const &g,
                                 cuda_body_t const &body, vec_t dir,
                                 mat_t<3, 2> T, float damping) {
  auto H = trans(T) *
           support(load_support(model, g, body.frame_from_body), dir).dx * T;
  H(0, 0) += damping;
  H(1, 1) += damping;
  H(0, 1) = H(1, 0) = .5f * (H(0, 1) + H(1, 0));
  return H;
}
__device__ bool inverse2(mat_t<2, 2> H, mat_t<2, 2> &out) {
  float determinant = H(0, 0) * H(1, 1) - H(0, 1) * H(1, 0);
  if (!(determinant > 0) || !isfinite(determinant))
    return false;
  out = {{H(1, 1) / determinant, -H(0, 1) / determinant, -H(1, 0) / determinant,
          H(0, 0) / determinant}};
  return finite(out);
}
// Unit eigenvector of the symmetric 2x2 H for its eigenvalue lambda, from the
// better conditioned of the two rows of (H - lambda I). A multiple of the
// identity has no preferred axis and returns the first one.
__device__ void eigenvector2(mat_t<2, 2> H, float lambda, float &x, float &y) {
  float x0 = H(0, 1), y0 = lambda - H(0, 0);
  float x1 = lambda - H(1, 1), y1 = H(1, 0);
  float n0 = hypotf(x0, y0), n1 = hypotf(x1, y1);
  if (n0 >= n1 && n0 > 0) {
    x = x0 / n0;
    y = y0 / n0;
  } else if (n1 > 0) {
    x = x1 / n1;
    y = y1 / n1;
  } else {
    x = 1;
    y = 0;
  }
}
// One thread per pair slot: adopt a converged query witness, and keep active
// features that need a patch.
__device__ bool screen_patch(simulation_view_t v, std::size_t index) {
  auto j = index / v.pair_capacity, k = index % v.pair_capacity;
  if (!pair_ready(v, j, k))
    return false;
  auto &f = v.features[index];
  if (!f.active)
    return false;
  if (v.query_active[index]) {
    auto const &r = v.query_results[index];
    if ((r.status != cuda_query_status_e::success &&
         r.status != cuda_query_status_e::ill_conditioned) ||
        r.termination != cuda_termination_e::converged)
      return false;
    f.gap = r.gap;
    store(f.normal, load(r.normal));
    store(f.first, load(r.point_first));
    store(f.second, load(r.point_second));
  }
  return v.phases[j].config.dim >= 4;
}
// One warp evaluates a screened feature's contact patch.
__device__ void evaluate_patch(simulation_view_t v, std::size_t index) {
  auto j = index / v.pair_capacity;
  auto &f = v.features[index];
  unsigned lane = threadIdx.x % 32;
  auto cfg = v.phases[j].config;
  auto q = v.queries[index];
  auto const &b1 = v.bodies[j * v.scene.body_capacity + q.first],
             &b2 = v.bodies[j * v.scene.body_capacity + q.second];
  auto m1 = v.scene.models[b1.model], m2 = v.scene.models[b2.model];
  auto const &g1 = m1.geometries[q.geometry_first],
             &g2 = m2.geometries[q.geometry_second];
  float mu = g1.friction + g2.friction > 0
                 ? 2 * g1.friction * g2.friction / (g1.friction + g2.friction)
                 : 0;
  float a = 0, b = 0;
  auto n = unit(load(f.normal));
  auto T = tangent(n, false);
  float axis_x = 1, axis_y = 0;
  if (f.gap < cfg.patch_eps) {
    float depth = cfg.patch_eps - f.gap;
    bool dsf1 = g1.kind == cuda_geometry_e::dsf_vert,
         dsf2 = g2.kind == cuda_geometry_e::dsf_vert;
    mat_t<2, 2> H1, H2, H;
    if (dsf1)
      H1 = curvature(m1, g1, b1, n, T, cfg.patch_damping);
    if (dsf2)
      H2 = curvature(m2, g2, b2, -n, T, cfg.patch_damping);
    bool valid = true;
    if (dsf1 && dsf2) {
      mat_t<2, 2> A, B;
      valid = inverse2(H1, A) && inverse2(H2, B);
      H = (A + B) * (1 / depth);
    } else
      H = (dsf1 ? H1 : H2) * depth;
    float high =
        .5f * (H(0, 0) + H(1, 1) + hypotf(H(0, 0) - H(1, 1), 2 * H(0, 1)));
    float low = (H(0, 0) * H(1, 1) - H(0, 1) * H(1, 0)) / high;
    if (valid && low > 0 && isfinite(high) && isfinite(low)) {
      if (dsf1 && dsf2) {
        a = sqrtf(2 / low);
        b = sqrtf(2 / high);
      } else {
        a = sqrtf(2 * high);
        b = sqrtf(2 * low);
      }
      // The major semi-axis a lies along the eigenvector it came from.
      eigenvector2(H, dsf1 && dsf2 ? low : high, axis_x, axis_y);
    }
  }
  if (lane == 0) {
    f.torsion =
        mu > 0 ? fmaxf(torsion_coefficient(mu, a, b), 2.220446049250313e-16f)
               : 0;
    f.semi_axis[0] = a;
    f.semi_axis[1] = b;
    store(f.axis, unit(vec(T(0, 0), T(1, 0), T(2, 0)) * axis_x +
                       vec(T(0, 1), T(1, 1), T(2, 1)) * axis_y));
  }
}
__global__ void screen_patches(simulation_view_t v) {
  auto index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < v.scene.batch * v.pair_capacity && screen_patch(v, index))
    v.pair_list[atomicAdd(v.pair_list_count, 1u)] = index;
}
__global__ void patches(simulation_view_t v) {
  auto warps = std::size_t(gridDim.x) * blockDim.x / 32;
  for (auto w = (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
       w < *v.pair_list_count; w += warps)
    evaluate_patch(v, v.pair_list[w]);
}
// Scene-frame direction of contact row r: force along (t1, t2, n) for rows
// 0-2, moment about (n, q_a, q_b) for rows 3-5, with q_b = n x q_a.
// Constant column indices keep T in registers rather than local memory.
__device__ vec_t row_axis(int r, vec_t n, mat_t<3, 2> const &T, vec_t q_a) {
  if (r == 0)
    return vec(T(0, 0), T(1, 0), T(2, 0));
  if (r == 1)
    return vec(T(0, 1), T(1, 1), T(2, 1));
  if (r < 4)
    return n;
  return r == 4 ? q_a : cross(n, q_a);
}
__device__ void fail_capacity(simulation_view_t v, unsigned j,
                              cuda_resource_e resource, std::size_t required,
                              std::size_t capacity) {
  auto &job = v.scene.jobs[j];
  job.status = cuda_status_e::capacity_overflow;
  job.resource = resource;
  job.required = required;
  job.capacity = capacity;
  v.progress[j].status = 4;
  v.constraints.jobs[j].status = 5;
}
// Return the dynamic incidence count, zero for inactive pairs, or -1 for
// unresolved geometry. Stable ranks are assigned separately by a block scan.
__device__ int select_contact(simulation_view_t v, unsigned j, int k) {
  auto cfg = v.phases[j].config;
  auto *bodies = v.bodies + j * v.scene.body_capacity;
  auto index = j * v.pair_capacity + k;
  auto q = v.queries[index];
  auto &f = v.features[index];
  auto &warm = v.warm[index];
  if (!f.active) {
    warm.valid = 0;
    return 0;
  }
  if (v.query_active[index]) {
    auto const &result = v.query_results[index];
    if (result.termination != cuda_termination_e::converged) {
      float scale = 0;
      for (int side = 0; side < 2; ++side) {
        auto const &body = bodies[side ? q.second : q.first];
        auto const &g =
            v.scene.models[body.model]
                .geometries[side ? q.geometry_second : q.geometry_first];
        for (int a = 0; a < 3; ++a)
          scale += fabsf(body.frame_from_body.value[a]) +
                   fabsf(g.body_from_geometry.value[a]) +
                   fabsf(g.bounds.min[a]) + fabsf(g.bounds.max[a]);
      }
      if (support_separated(result, cfg.margin, scale)) {
        warm.valid = 0;
        f.active = 0;
        return 0;
      }
    }
    // Simulation consumes witnesses, not implicit pose derivatives. Contact
    // directions can stall near the FP32 resolution floor, as in posegen.
    bool stalled = result.termination == cuda_termination_e::iteration_limit &&
                   result.residual <= 5e-6f;
    if ((result.status != cuda_query_status_e::success &&
         result.status != cuda_query_status_e::ill_conditioned) ||
        (result.termination != cuda_termination_e::converged && !stalled)) {
      return -1;
    }
    f.gap = result.gap;
    store(f.first, load(result.point_first));
    store(f.second, load(result.point_second));
    store(f.normal, load(result.normal));
  }
  if (!isfinite(f.gap) || !finite(load(f.first)) || !finite(load(f.second)) ||
      !finite(load(f.normal))) {
    return -1;
  }
  if (f.gap > cfg.margin) {
    warm.valid = 0;
    f.active = 0;
    return 0;
  }
  auto const &b1 = bodies[q.first], &b2 = bodies[q.second];
  return (b1.mobility == 2) + (b2.mobility == 2);
}
__global__ void assemble(simulation_view_t v) {
  unsigned j = blockIdx.x;
  if (v.progress[j].status || v.scene.jobs[j].status != cuda_status_e::ready ||
      v.constraints.jobs[j].pending)
    return;
  auto &job = v.constraints.jobs[j];
  auto cfg = v.phases[j].config;
  auto *bodies = v.bodies + j * v.scene.body_capacity;
  auto *nodes = v.constraints.bodies + j * v.constraints.body_capacity;
  auto *tiles = v.constraints.contacts + j * v.constraints.contact_tiles;
  using Scan = cub::BlockScan<int, 128>;
  __shared__ Scan::TempStorage scratch;
  __shared__ int incidence_count;
  __shared__ unsigned first_error;
  if (threadIdx.x == 0)
    incidence_count = 0;
  __syncthreads();
  for (unsigned base = 0; base < v.pair_counts[j]; base += 128) {
    unsigned k = base + threadIdx.x;
    if (threadIdx.x == 0)
      first_error = UINT_MAX;
    int sides = k < v.pair_counts[j] ? select_contact(v, j, k) : 0;
    int contact_offset, contact_total, incidence_offset, incidence_total;
    Scan(scratch).ExclusiveSum(int(sides > 0), contact_offset, contact_total);
    __syncthreads();
    Scan(scratch).ExclusiveSum(sides > 0 ? sides : 0, incidence_offset,
                               incidence_total);
    __syncthreads();
    int contacts_required = job.contacts + contact_offset + 1;
    int incidences_required = incidence_count + incidence_offset + sides;
    bool contact_overflow = sides > 0 && contacts_required > v.contact_capacity;
    bool incidence_overflow =
        sides > 0 && incidences_required > v.constraints.incidence_capacity;
    if (sides < 0 || contact_overflow || incidence_overflow)
      atomicMin(&first_error, k);
    __syncthreads();
    // Report the earliest failed pair, preserving serial capacity/error order.
    if (first_error != UINT_MAX) {
      if (k == first_error) {
        if (sides < 0) {
          v.progress[j].status = job.status = 5;
          v.progress[j].failed_pair = k;
        } else if (contact_overflow) {
          fail_capacity(v, j, cuda_resource_e::contacts, contacts_required,
                        v.contact_capacity);
        } else {
          fail_capacity(v, j, cuda_resource_e::incidences, incidences_required,
                        v.constraints.incidence_capacity);
        }
      }
      return;
    }
    if (sides > 0) {
      auto index = j * v.pair_capacity + k;
      auto q = v.queries[index];
      auto &f = v.features[index];
      auto const &warm = v.warm[index];
      auto const &b1 = bodies[q.first], &b2 = bodies[q.second];
      f.contact = job.contacts + contact_offset;
      auto c = contact_at(tiles, f.contact);
      c.first = b1.mobility == 2 ? q.first : q.second;
      c.second = sides == 2 ? int(q.second) : -1;
      atomicAdd(&nodes[c.first].count, 1);
      if (c.second >= 0)
        atomicAdd(&nodes[c.second].count, 1);
      auto const &g1 = v.scene.models[b1.model].geometries[q.geometry_first];
      auto const &g2 = v.scene.models[b2.model].geometries[q.geometry_second];
      c.friction = f.friction =
          g1.friction + g2.friction > 0
              ? 2 * g1.friction * g2.friction / (g1.friction + g2.friction)
              : 0;
      // Matches the CPU simulator: moment rows are scaled by the length L
      // with L^2 * sum 1/I = sum 1/m, and the projection lengths divided by L.
      float inv_mass = 0, inv_inertia = 0;
      for (int side = 0; side < 2; ++side) {
        auto const &b = side ? b2 : b1;
        if (b.mobility == 2) {
          auto const &m = *v.scene.models[b.model].model;
          inv_mass += 1 / m.mass;
          inv_inertia += 3 / (m.inertia[0] + m.inertia[4] + m.inertia[8]);
        }
      }
      float length = sqrtf(inv_mass / inv_inertia);
      c.torsion = f.torsion / length;
      c.semi_axis(0) = f.semi_axis[0] / length;
      c.semi_axis(1) = f.semi_axis[1] / length;
      auto normal = unit(load(f.normal));
      store(f.normal, normal);
      auto T = tangent(normal, false);
      auto q_a = load(f.axis);
      for (int r = 0; r < cfg.dim; ++r) {
        c.error(r) =
            r == 2 ? fmaxf(v.body_state[j * v.scene.body_capacity + q.first]
                               .error_reduction,
                           v.body_state[j * v.scene.body_capacity + q.second]
                               .error_reduction) *
                         f.gap
                   : 0;
        auto axis = row_axis(r, normal, T, q_a);
        for (int side = 0; side < 2; ++side) {
          auto const &b = side ? b2 : b1;
          auto lever =
              load(side ? f.second : f.first) - position(b.frame_from_body);
          auto R = rotation(b.frame_from_body);
          int dynamic_side = side && b1.mobility == 2 ? 1 : 0;
          for (int a = 0; a < 6; ++a) {
            float value =
                a < 3 ? axis(a)
                      : dot(axis,
                            cross(vec(R(0, a - 3), R(1, a - 3), R(2, a - 3)),
                                  lever));
            if (r >= 3)
              value = a < 3 ? 0
                            : -length * dot(axis, vec(R(0, a - 3),
                                                      R(1, a - 3),
                                                      R(2, a - 3)));
            value *= (side ? cfg.dt : -cfg.dt);
            if (b.mobility == 2)
              c.jac(dynamic_side, 6 * r + a) = value;
            else if (b.mobility == 1)
              c.error(r) += value * (a < 3 ? b.linear[a] : b.angular[a - 3]);
          }
        }
        // Re-express the scene-frame warm wrench in this step's rows.
        int o = r < 3 ? 0 : 3;
        float impulse = 0, auxiliary[2] = {};
        if (warm.valid)
          for (int a = 0; a < 3; ++a) {
            impulse += axis(a) * warm.impulse[o + a];
            for (int side = 0; side < 2; ++side)
              auxiliary[side] += axis(a) * warm.auxiliary[side][o + a];
          }
        c.impulse(r) = impulse;
        for (int side = 0; side < 2; ++side)
          c.auxiliary(side, r) = auxiliary[side];
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      job.contacts += contact_total;
      incidence_count += incidence_total;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    int offset = 0;
    for (int n = 0; n < job.bodies; ++n) {
      nodes[n].offset = offset;
      offset += nodes[n].count;
    }
    v.scene.jobs[j].contact_count = job.contacts;
    v.scene.jobs[j].incidence_count = incidence_count;
  }
  __syncthreads();
  auto *adj = const_cast<int *>(v.constraints.adjacency) +
              j * v.constraints.incidence_capacity;
  // Each body gathers its incidences in contact order. Integer count atomics
  // above do not change the subsequent floating-point summation order.
  for (int n = threadIdx.x; n < job.bodies; n += blockDim.x) {
    int offset = nodes[n].offset;
    for (int k = 0; k < job.contacts; ++k) {
      auto c = contact_at(tiles, k);
      if (c.first == n)
        adj[offset++] = 2 * k;
      if (c.second == n)
        adj[offset++] = 2 * k + 1;
    }
  }
}
__global__ void integrate(simulation_view_t v) {
  unsigned j = blockIdx.x;
  auto &p = v.progress[j];
  if (p.status || v.scene.jobs[j].status != cuda_status_e::ready)
    return;
  auto const &job = v.constraints.jobs[j];
  if (job.pending)
    return;
  if (job.status == 4) {
    if (!threadIdx.x)
      p.status = 6;
    return;
  }
  auto phase = v.phases[j];
  auto *bodies = v.bodies + j * v.scene.body_capacity;
  __shared__ float energies[128], integrals[128];
  __shared__ int failed, excursion_exceeded;
  if (!threadIdx.x) {
    failed = 0;
    excursion_exceeded = 0;
  }
  energies[threadIdx.x] = integrals[threadIdx.x] = 0;
  __syncthreads();
  for (int n = threadIdx.x; n < job.bodies; n += blockDim.x) {
    auto &b = bodies[n];
    auto &state = v.body_state[j * v.scene.body_capacity + n];
    if (b.mobility == 2) {
      auto const &node =
          v.constraints.bodies[j * v.constraints.body_capacity + n];
      store(b.linear, load(node.velocity));
      store(b.angular, load(node.velocity + 3));
    }
    if (b.mobility != 0) {
      auto delta = load(b.angular) * phase.config.dt;
      float angle = norm(delta);
      float scale = angle > 1e-6f ? sinf(.5f * angle) / angle : .5f;
      cuda_pose_t dq{{0, 0, 0, delta(0) * scale, delta(1) * scale,
                      delta(2) * scale, cosf(.5f * angle)}};
      auto pose = compose(b.frame_from_body, dq);
      for (int a = 0; a < 3; ++a)
        pose.value[a] += phase.config.dt * b.linear[a];
      for (float value : pose.value)
        if (!isfinite(value))
          atomicExch(&failed, 1);
      b.frame_from_body = pose;
    }
    if (state.monitored && b.mobility == 2 && phase.excursion) {
      // FP64 references match host trial_outcome. The guard only defers an
      // ambiguous threshold crossing to full-history host classification.
      double distance2 = 0, norm2 = 0, dot_q = 0;
      for (int a = 0; a < 3; ++a) {
        double delta = double(b.frame_from_body.value[a]) - state.reference_pose[a];
        distance2 += delta * delta;
      }
      for (int a = 3; a < 7; ++a) {
        double q = b.frame_from_body.value[a];
        norm2 += q * q;
        dot_q += q * state.reference_pose[a];
      }
      double angle = 2 * acos(fmin(1., fabs(dot_q) / sqrt(norm2)));
      double excursion = sqrt(distance2) + phase.rotation_weight * angle;
      if (excursion > phase.excursion_limit + 1e-7 * (1 + phase.rotation_weight))
        atomicExch(&excursion_exceeded, 1);
    }
    if (state.monitored && phase.robustness) {
      // Validation guarantees exactly one monitored body per robustness job.
      p.robustness_energy = robustness_energy(b, state);
      p.robustness_integral += sqrt(fmax(p.robustness_energy, 0.)) * phase.metric_dt;
      if (!isfinite(p.robustness_energy) || !isfinite(p.robustness_integral))
        atomicExch(&failed, 1);
    }
    if (state.monitored) {
      auto const &m = *v.scene.models[b.model].model;
      float energy =
          b.mobility == 0
              ? 0
              : dot(load(b.linear), load(b.linear)) +
                    dot(load(b.angular), inertia(m) * load(b.angular)) / m.mass;
      auto &integral = v.motion_integrals[j * v.scene.body_capacity + n];
      integral += sqrtf(fmaxf(energy, 0.f)) * phase.config.dt;
      if (!isfinite(energy) || !isfinite(integral))
        atomicExch(&failed, 1);
      energies[threadIdx.x] = fmaxf(energies[threadIdx.x], energy);
      integrals[threadIdx.x] = fmaxf(integrals[threadIdx.x], integral);
    }
  }
  for (int k = threadIdx.x; k < v.pair_counts[j]; k += blockDim.x) {
    auto index = j * v.pair_capacity + k;
    auto const &f = v.features[index];
    auto &warm = v.warm[index];
    warm.valid = f.active && f.contact >= 0;
    if (warm.valid) {
      auto c = contact_at(
          v.constraints.contacts + j * v.constraints.contact_tiles, f.contact);
      auto normal = load(f.normal);
      auto T = tangent(normal, false);
      auto q_a = load(f.axis);
      warm = {1};
      for (int r = 0; r < job.dim; ++r) {
        auto axis = row_axis(r, normal, T, q_a);
        int o = r < 3 ? 0 : 3;
        for (int a = 0; a < 3; ++a) {
          warm.impulse[o + a] += axis(a) * c.impulse(r);
          for (int side = 0; side < 2; ++side)
            warm.auxiliary[side][o + a] += axis(a) * c.auxiliary(side, r);
        }
      }
    }
  }
  __syncthreads();
  if (!threadIdx.x) {
    ++p.steps;
    ++p.elapsed_steps;
    p.unconverged_steps += job.status != 1;
    p.energy = p.motion_integral = 0;
    for (int t = 0; t < 128; ++t) {
      p.energy = fmaxf(p.energy, energies[t]);
      p.motion_integral = fmaxf(p.motion_integral, integrals[t]);
    }
    if (phase.robustness) {
      double elapsed = p.steps * phase.metric_dt;
      bool quiet = p.robustness_energy < phase.metric_energy_threshold;
      bool near_limit = p.robustness_integral > .9 * phase.metric_motion_limit;
      p.settled_steps = quiet && elapsed > phase.min_time ? p.settled_steps + 1 : 0;
      p.quiet_steps = (quiet || near_limit) && elapsed > phase.min_time ? p.quiet_steps + 1 : 0;
      if (failed)
        p.status = 6;
      else if (p.robustness_integral > phase.metric_motion_limit)
        p.status = 3;
      else if (p.quiet_steps >= phase.quiet_steps)
        p.status = 2;
      else if (elapsed > phase.max_time || p.steps >= phase.steps)
        p.status = 1;
    } else {
      if (p.energy < phase.energy_threshold) {
        if (p.elapsed_steps > phase.min_steps)
          ++p.quiet_steps;
      } else
        p.quiet_steps = 0;
      if (failed)
        p.status = 6;
      else if (excursion_exceeded)
        p.status = 8;
      else if (phase.motion_limit > 0 && p.motion_integral > phase.motion_limit)
        p.status = 3;
      else if (phase.quiet_steps && p.quiet_steps >= phase.quiet_steps &&
               p.elapsed_steps > phase.min_steps)
        p.status = 2;
      else if (p.steps >= phase.steps)
        p.status = 1;
      else if (phase.stop_if_quiet_impossible) {
        unsigned remaining = phase.steps - p.steps;
        unsigned gated = phase.min_steps > p.elapsed_steps
                             ? min(remaining, phase.min_steps - p.elapsed_steps) : 0;
        if (p.quiet_steps + remaining - gated < phase.quiet_steps)
          p.status = 9;
      }
    }
  }
  __syncthreads();
  if ((p.status <= 3 || p.status == 8 || p.status == 9) && phase.sample_stride &&
      (p.status || p.steps % phase.sample_stride == 0)) {
    for (int n = threadIdx.x; n < job.bodies; n += blockDim.x) {
      int slot = v.body_state[j * v.scene.body_capacity + n].sample_slot;
      if (slot >= 0)
        v.samples[(j * v.sample_capacity + p.samples) * v.sample_body_capacity +
                  slot] = bodies[n];
    }
    __syncthreads();
    if (!threadIdx.x)
      v.sample_steps[j * v.sample_capacity + p.samples++] = p.steps;
  }
}
} // namespace
void simulation_begin(simulation_view_t v, cudaStream_t s) {
  begin<<<v.scene.batch, 128, 0, s>>>(v);
}
void simulation_prepare(simulation_view_t v, cudaStream_t s) {
  dynamics<<<v.scene.batch, 128, 0, s>>>(v);
  auto blocks = (v.scene.batch * v.pair_capacity + 127) / 128;
  cudaMemsetAsync(v.pair_list_count, 0, sizeof(unsigned), s);
  screen_features<<<blocks, 128, 0, s>>>(v);
  features<<<blocks, 128, 0, s>>>(v);
}
void simulation_assemble(simulation_view_t v, cudaStream_t s) {
  auto blocks = (v.scene.batch * v.pair_capacity + 127) / 128;
  cudaMemsetAsync(v.pair_list_count, 0, sizeof(unsigned), s);
  screen_patches<<<blocks, 128, 0, s>>>(v);
  patches<<<blocks, 128, 0, s>>>(v);
  assemble<<<v.scene.batch, 128, 0, s>>>(v);
}
void simulation_integrate(simulation_view_t v, cudaStream_t s) {
  integrate<<<v.scene.batch, 128, 0, s>>>(v);
}
} // namespace stacking_core::cuda_detail
