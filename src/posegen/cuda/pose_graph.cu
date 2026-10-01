#include "../../cuda/bounds.cuh"
#include "posegen.cuh"
namespace stacking_core::cuda_detail {
namespace {
__device__ void overflow(pose_view_t v, int j, cuda_resource_e resource,
                         std::size_t required, std::size_t cap) {
  auto &out = v.scene.jobs[j];
  out.status = cuda_status_e::capacity_overflow;
  out.resource = resource;
  out.required = required;
  out.capacity = cap;
  v.jobs[j].status = 5;
}
__device__ void query(pose_view_t v, int j, int index, cuda_query_t q) {
  q.job = j;
  auto slot = j * v.query_capacity + index;
  v.queries[slot] = q;
  v.query_active[slot] = 1;
}
__device__ bool keep_pair(scene_data_t s, cuda_body_t const &a,
                          cuda_body_t const &b, unsigned ga, unsigned gb,
                          float margin) {
  auto ma = s.models[a.model], mb = s.models[b.model];
  return intersects(bounds(ma.model->bounds, a.frame_from_body),
                    bounds(mb.model->bounds, b.frame_from_body), margin) &&
         intersects(bounds(ma.geometries[ga].bounds,
                           compose(a.frame_from_body,
                                   ma.geometries[ga].body_from_geometry)),
                    bounds(mb.geometries[gb].bounds,
                           compose(b.frame_from_body,
                                   mb.geometries[gb].body_from_geometry)),
                    margin);
}
__global__ void queries(pose_view_t v) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= v.scene.batch)
    return;
  auto &p = v.jobs[j];
  for (std::size_t q = 0; q < v.query_capacity; ++q)
    v.query_active[j * v.query_capacity + q] = 0;
  if (p.status)
    return;
  auto const &scene = v.scene.jobs[j];
  auto *b = v.scene_bodies + j * v.scene.body_capacity;
  int ground_cap = v.scene.geometry_capacity,
      extra = ground_cap + 2 * v.pair_capacity;
  for (unsigned n = 0; n < scene.body_count; ++n) {
    if (b[n].tags & 6)
      continue;
    if (n != p.candidate && p.evals)
      continue;
    for (unsigned g = 0; g < b[n].geometry_count; ++g) {
      cuda_query_t q;
      q.kind = cuda_query_kind_e::ground;
      q.first = n;
      q.geometry_first = g;
      q.bound = p.config.ground_height;
      query(v, j, b[n].geometry_offset + g, q);
    }
  }
  if (!p.evals) {
    p.scene_pairs = 0;
    for (unsigned a = 0; a < scene.body_count; ++a)
      for (unsigned c = a + 1; c < scene.body_count; ++c) {
        if (a == p.candidate || c == p.candidate ||
            ((b[a].tags | b[c].tags) & 2) ||
            ((b[a].tags & 4) && (b[c].tags & 4)))
          continue;
        for (unsigned ga = 0; ga < b[a].geometry_count; ++ga)
          for (unsigned gc = 0; gc < b[c].geometry_count; ++gc) {
            if (!keep_pair(v.scene, b[a], b[c], ga, gc, p.config.scene_tol))
              continue;
            if (p.scene_pairs >= v.pair_capacity) {
              overflow(v, j, cuda_resource_e::pairs, p.scene_pairs + 1,
                       v.pair_capacity);
              return;
            }
            cuda_query_t q;
            q.kind = cuda_query_kind_e::contact;
            q.first = a;
            q.second = c;
            q.geometry_first = ga;
            q.geometry_second = gc;
            query(v, j, ground_cap + p.scene_pairs++, q);
          }
      }
  }
  p.candidate_pairs = 0;
  for (unsigned n = 0; n < scene.body_count; ++n) {
    if (n == p.candidate || b[n].tags & 2)
      continue;
    for (unsigned g = 0; g < b[n].geometry_count; ++g)
      for (unsigned c = 0; c < b[p.candidate].geometry_count; ++c) {
        if (!keep_pair(v.scene, b[n], b[p.candidate], g, c,
                       p.config.candidate_tol))
          continue;
        if (p.candidate_pairs + p.scene_pairs >= v.pair_capacity) {
          overflow(v, j, cuda_resource_e::pairs,
                   p.candidate_pairs + p.scene_pairs + 1, v.pair_capacity);
          return;
        }
        cuda_query_t q;
        q.kind = cuda_query_kind_e::contact;
        q.first = n;
        q.second = p.candidate;
        q.geometry_first = g;
        q.geometry_second = c;
        query(v, j, ground_cap + v.pair_capacity + p.candidate_pairs++, q);
      }
  }
  for (int face = 0; face < 4; ++face) {
    cuda_query_t q;
    q.kind = cuda_query_kind_e::box;
    q.first = p.candidate;
    q.direction[2] = 0;
    q.direction[face / 2] = face % 2 ? 1 : -1;
    q.bound =
        q.direction[face / 2] * p.initial.value[face / 2] + p.config.w_box / 2;
    query(v, j, extra + face, q);
  }
  cuda_query_t lower;
  lower.kind = cuda_query_kind_e::body_support;
  lower.first = p.candidate;
  lower.direction[2] = -1;
  query(v, j, extra + 4, lower);
  for (unsigned n = 0; n < scene.body_count; ++n)
    if (b[n].tags & 2) {
      cuda_query_t q;
      q.kind = cuda_query_kind_e::hausdorff;
      q.first = n;
      q.second = p.candidate;
      query(v, j, extra + 5 + n, q);
    }
  v.scene.jobs[j].pair_count = p.scene_pairs + p.candidate_pairs;
  ++p.evals;
}
__device__ bool good(cuda_query_result_t const &f, bool derivatives) {
  if (!isfinite(f.gap))
    return false;
  if (f.termination != cuda_termination_e::converged)
    return false;
  return f.status == cuda_query_status_e::success ||
         (!derivatives && f.status == cuda_query_status_e::ill_conditioned);
}
// Any support direction supplies a separating-plane lower bound. A pair
// already beyond the activation margin needs no optimized contact derivative.
__device__ bool separated(cuda_query_result_t const &f, float margin) {
  if (f.status != cuda_query_status_e::success &&
      f.status != cuda_query_status_e::ill_conditioned)
    return false;
  float gap = 0;
  for (int k = 0; k < 3; ++k)
    gap += (f.point_second[k] - f.point_first[k]) * f.normal[k];
  return isfinite(gap) && gap > margin;
}
__device__ int root(pose_body_t *b, int n) {
  while (b[n].component != n)
    n = b[n].component;
  return n;
}
__device__ matrix_t frame(vec_t n) {
  vec_t t;
  if (fabsf(n(0)) > 1e-12f * fabsf(n(2)) || fabsf(n(1)) > 1e-12f * fabsf(n(2)))
    t = unit(vec(-n(1), n(0), 0));
  else
    t = unit(vec(0, -n(2), n(1)));
  auto u = cross(n, t);
  matrix_t R;
  for (int r = 0; r < 3; ++r) {
    R(r, 0) = t(r);
    R(r, 1) = u(r);
    R(r, 2) = n(r);
  }
  return R;
}
__device__ bool add_contact(pose_view_t v, int j, int index) {
  auto &p = v.jobs[j];
  auto *fc = v.force.contacts + j * v.force.contact_capacity;
  auto *meta = v.contacts + j * v.force.contact_capacity;
  auto const &q = v.queries[j * v.query_capacity + index];
  auto const &f = v.features[j * v.query_capacity + index];
  if (p.contacts >= v.force.contact_capacity) {
    overflow(v, j, cuda_resource_e::contacts, p.contacts + 1,
             v.force.contact_capacity);
    return false;
  }
  int c = p.contacts++;
  auto &m = meta[c];
  m = {};
  fc[c] = {};
  m.first = q.first;
  m.second = q.kind == cuda_query_kind_e::ground ? -1 : int(q.second);
  m.geometry_first = q.geometry_first;
  m.geometry_second = m.second < 0 ? -1 : int(q.geometry_second);
  m.query = index;
  m.gap = f.gap;
  vec_t n =
      m.second < 0 ? vec(0, 0, 1) : vec(f.normal[0], f.normal[1], f.normal[2]);
  auto R = frame(n);
  for (int k = 0; k < 9; ++k)
    m.rotation[k] = R.v[k];
  for (int k = 0; k < 3; ++k) {
    m.normal[k] = n(k);
    m.point[0][k] = f.point_first[k];
    m.point[1][k] = f.point_second[k];
  }
  auto *bodies = v.scene_bodies + j * v.scene.body_capacity;
  float mu = v.scene.models[bodies[m.first].model]
                 .geometries[m.geometry_first]
                 .friction;
  float other = m.second < 0 ? 2.f
                             : v.scene.models[bodies[m.second].model]
                                   .geometries[m.geometry_second]
                                   .friction;
  fc[c].friction = mu + other > 0 ? 2 * mu * other / (mu + other) : 0;
  ++v.force.bodies[j * v.force.body_capacity + m.first].count;
  if (m.second >= 0)
    ++v.force.bodies[j * v.force.body_capacity + m.second].count;
  return true;
}
__global__ void graph(pose_view_t v) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= v.scene.batch)
    return;
  auto &p = v.jobs[j];
  auto &job = v.force.jobs[j];
  job = {};
  job.status = 4;
  if (p.status)
    return;
  auto const &scene = v.scene.jobs[j];
  auto *sb = v.scene_bodies + j * v.scene.body_capacity;
  auto *pb = v.bodies + j * v.scene.body_capacity;
  auto *b = v.force.bodies + j * v.force.body_capacity;
  auto *e = v.force.contacts + j * v.force.contact_capacity;
  auto *inc = v.force.incidences + j * v.force.incidence_capacity;
  auto *m = v.contacts + j * v.force.contact_capacity;
  auto *warm = v.warm + j * v.force.contact_capacity;
  auto *f = v.features + j * v.query_capacity;
  auto *q = v.queries + j * v.query_capacity;
  // Snapshot the last evaluated graph, including rejected-trial scratch.
  p.old_contacts = p.contacts;
  for (int c = 0; c < p.old_contacts; ++c) {
    warm[c].contact = m[c];
    warm[c].used = 0;
    for (int k = 0; k < 3; ++k)
      warm[c].representative[k] = e[c].representative[k];
    warm[c].incidence[0] = inc[e[c].first];
    if (e[c].second >= 0)
      warm[c].incidence[1] = inc[e[c].second];
  }
  p.contacts = 0;
  for (unsigned n = 0; n < scene.body_count; ++n) {
    pb[n].component = n;
    pb[n].reachable = 0;
    b[n] = {};
    b[n].mass = pb[n].mass;
    b[n].boundary = (sb[n].tags & 6) != 0;
    b[n].candidate = n == p.candidate;
  }
  int ground_cap = v.scene.geometry_capacity,
      candidate_start = ground_cap + v.pair_capacity;
  for (int c = 0; c < p.scene_pairs; ++c) {
    int idx = ground_cap + c;
    if (!good(f[idx], false) && !separated(f[idx], p.config.scene_tol)) {
      p.failed_query = idx;
      p.status = 3;
      return;
    }
    if (f[idx].gap < p.config.scene_tol)
      pb[root(pb, q[idx].first)].component = root(pb, q[idx].second);
  }
  for (int c = 0; c < p.candidate_pairs; ++c) {
    int idx = candidate_start + c;
    if (!good(f[idx], true) && !separated(f[idx], p.config.candidate_tol)) {
      p.failed_query = idx;
      p.status = 3;
      return;
    }
    if (f[idx].gap < p.config.candidate_tol)
      pb[root(pb, q[idx].first)].reachable = 1;
  }
  for (unsigned n = 0; n < scene.body_count; ++n)
    pb[n].reachable = pb[root(pb, n)].reachable;
  for (unsigned n = 0; n < scene.body_count; ++n) {
    if (sb[n].tags & 6 || (n != p.candidate && !pb[n].reachable))
      continue;
    for (unsigned g = 0; g < sb[n].geometry_count; ++g) {
      int idx = sb[n].geometry_offset + g;
      if (!good(f[idx], n == p.candidate)) {
        p.failed_query = idx;
        p.status = 3;
        return;
      }
      if ((n == p.candidate || f[idx].gap < p.config.scene_tol) &&
          !add_contact(v, j, idx))
        return;
    }
  }
  for (int c = 0; c < p.scene_pairs; ++c) {
    int idx = ground_cap + c;
    if (pb[q[idx].first].reachable && pb[q[idx].second].reachable &&
        f[idx].gap < p.config.scene_tol)
      if (!add_contact(v, j, idx))
        return;
  }
  for (int c = 0; c < p.candidate_pairs; ++c) {
    int idx = candidate_start + c;
    if (f[idx].gap < p.config.candidate_tol && !add_contact(v, j, idx))
      return;
  }
  int count = 0;
  for (unsigned n = 0; n < scene.body_count; ++n) {
    b[n].offset = count;
    count += b[n].count;
    b[n].count = 0;
  }
  if (count > v.force.incidence_capacity) {
    overflow(v, j, cuda_resource_e::incidences, count,
             v.force.incidence_capacity);
    return;
  }
  bool enabled = p.config.force.k_comp != 0;
  for (float x : p.config.force.wrench)
    enabled |= x != 0;
  for (int c = 0; c < p.contacts; ++c) {
    auto const &contact = m[c];
    int best = -1;
    float distance = INFINITY;
    for (int old = 0; old < p.old_contacts; ++old) {
      auto const &previous = warm[old].contact;
      if (warm[old].used || previous.first != contact.first ||
          previous.second != contact.second ||
          previous.geometry_first != contact.geometry_first ||
          previous.geometry_second != contact.geometry_second)
        continue;
      float d = 0;
      for (int side = 0; side < (contact.second < 0 ? 1 : 2); ++side)
        for (int k = 0; k < 3; ++k) {
          float dp = contact.point[side][k] - previous.point[side][k];
          float dn = contact.normal[k] - previous.normal[k];
          d += dp * dp + 1e-4f * dn * dn;
        }
      if (d < distance) {
        distance = d;
        best = old;
      }
    }
    if (distance > (contact.second < 0 ? 1 : 2) * .05f * .05f)
      best = -1;
    if (best >= 0)
      warm[best].used = 1;
    for (int side = 0; side < (contact.second < 0 ? 1 : 2); ++side) {
      int n = side ? contact.second : contact.first,
          slot = b[n].offset + b[n].count++;
      (side ? e[c].second : e[c].first) = slot;
      auto &a = inc[slot];
      a = {};
      a.body = n;
      a.pair = contact.second >= 0;
      float gap = fmaxf(0.f, contact.gap - p.config.eps_comp);
      a.gap_sq = n == p.candidate ? gap * gap : 0;
      a.base = p.config.force.rho + p.config.force.k_comp * a.gap_sq;
      matrix_t R;
      for (int k = 0; k < 9; ++k)
        R.v[k] = contact.rotation[k];
      vec_t point = vec(contact.point[side][0], contact.point[side][1],
                        contact.point[side][2]);
      auto torque = trans(R) * (-skew(point - position(sb[n].frame_from_body)));
      float sign = contact.second >= 0 && !side ? -1.f : 1.f;
      for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 3; ++k) {
          a.jac[6 * r + k] = sign * R(k, r);
          a.jac[6 * r + k + 3] = sign * torque(r, k);
        }
      if (enabled && best >= 0) {
        auto const &old = warm[best].incidence[side];
        for (int k = 0; k < 3; ++k) {
          a.force[k] = old.force[k];
          a.consensus[k] = old.consensus[k];
        }
        for (int k = 0; k < 4; ++k) {
          a.auxiliary[k] = old.auxiliary[k];
          a.contact_dual[k] = old.contact_dual[k];
        }
      }
    }
    if (enabled && best >= 0)
      for (int k = 0; k < 3; ++k)
        e[c].representative[k] = warm[best].representative[k];
  }
  job.config = p.config.force;
  job.beta_contact = p.config.beta_contact;
  job.beta_consensus = p.config.beta_consensus;
  job.bodies = scene.body_count;
  job.contacts = p.contacts;
  job.status = enabled ? 0 : 1;
  v.scene.jobs[j].contact_count = p.contacts;
  v.scene.jobs[j].incidence_count = count;
  ++p.rebuilds;
}
} // namespace
void pose_queries(pose_view_t v, cudaStream_t stream) {
  queries<<<(v.scene.batch + 31) / 32, 32, 0, stream>>>(v);
}
void pose_graph(pose_view_t v, cudaStream_t stream) {
  graph<<<(v.scene.batch + 31) / 32, 32, 0, stream>>>(v);
}
} // namespace stacking_core::cuda_detail
