#include "../../cuda/bounds.cuh"
#include "posegen.cuh"
#include <climits>
#include <cuda/functional>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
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
  int kind = q.kind == cuda_query_kind_e::contact     ? 1
             : q.kind == cuda_query_kind_e::hausdorff ? 2
                                                      : 0;
  auto offset = kind == 0   ? 0
                : kind == 1 ? v.queue.contact_offset
                            : v.queue.hausdorff_offset;
  auto count = v.queue.counts[3 * j + kind]++;
  v.queue.indices[j * v.queue.capacity + offset + count] = index;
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
// Append the kept items of one 32-item group, in lane order, as consecutive
// queries and queue entries. Returns the number of kept items, which may
// exceed room; only the first room items are written.
__device__ unsigned append_pairs(pose_view_t v, int j, bool keep, cuda_query_t q,
                                 unsigned slot, unsigned queued, unsigned room) {
  unsigned kept = __ballot_sync(0xffffffffu, keep);
  unsigned rank = __popc(kept & ((1u << threadIdx.x) - 1));
  if (keep && rank < room) {
    q.job = j;
    v.queries[j * v.query_capacity + slot + rank] = q;
    v.queue.indices[j * v.queue.capacity + v.queue.contact_offset + queued + rank] =
        slot + rank;
  }
  return __popc(kept);
}
// One warp per job. Lanes test 32 geometry pairs at a time; ballot ranks keep
// query slots and queue order identical to the serial body/geometry loops.
__global__ void queries(pose_view_t v) {
  int j = blockIdx.x, lane = threadIdx.x;
  if (j >= v.scene.batch)
    return;
  auto &p = v.jobs[j];
  bool start = !p.status && !p.phase && p.evals < v.max_evals;
  __syncwarp();
  if (lane == 0) {
    for (int kind = 0; kind < 3; ++kind)
      v.queue.counts[3 * j + kind] = 0;
    p.started = start;
    p.phase |= start;
  }
  __syncwarp();
  if (!start)
    return;
  auto const &scene = v.scene.jobs[j];
  auto *b = v.scene_bodies + j * v.scene.body_capacity;
  unsigned cap = v.pair_capacity, candidate = p.candidate, evals = p.evals;
  int ground_cap = v.scene.geometry_capacity,
      extra = ground_cap + 2 * v.pair_capacity;
  // Queue counts and pair totals stay uniform across lanes until written back.
  unsigned ground = 0, contacts = 0, scene_pairs = evals ? p.scene_pairs : 0,
           candidate_pairs = 0;
  for (unsigned n = 0; n < scene.body_count; ++n) {
    if ((b[n].tags & 6) || (n != candidate && evals))
      continue;
    for (unsigned g0 = 0; g0 < b[n].geometry_count; g0 += 32) {
      unsigned g = g0 + lane;
      bool keep = g < b[n].geometry_count;
      unsigned kept = __ballot_sync(0xffffffffu, keep);
      if (keep) {
        cuda_query_t q;
        q.kind = cuda_query_kind_e::ground;
        q.first = n;
        q.geometry_first = g;
        q.bound = p.config.ground_height;
        q.job = j;
        auto index = b[n].geometry_offset + g;
        v.queries[j * v.query_capacity + index] = q;
        v.queue.indices[j * v.queue.capacity + ground + __popc(kept & ((1u << lane) - 1))] =
            index;
      }
      ground += __popc(kept);
    }
  }
  auto stop = [&](bool scene_overflow) {
    if (lane == 0) {
      v.queue.counts[3 * j] = ground;
      v.queue.counts[3 * j + 1] = contacts;
      p.scene_pairs = scene_pairs;
      if (!scene_overflow)
        p.candidate_pairs = candidate_pairs;
      overflow(v, j, cuda_resource_e::pairs, cap + 1, cap);
    }
  };
  if (!evals)
    for (unsigned a = 0; a < scene.body_count; ++a)
      for (unsigned c = a + 1; c < scene.body_count; ++c) {
        if (a == candidate || c == candidate ||
            ((b[a].tags | b[c].tags) & 2) ||
            ((b[a].tags & 4) && (b[c].tags & 4)))
          continue;
        unsigned width = b[c].geometry_count,
                 total = b[a].geometry_count * width;
        for (unsigned t0 = 0; t0 < total; t0 += 32) {
          unsigned t = t0 + lane, ga = width ? t / width : 0, gc = width ? t % width : 0;
          bool keep = t < total &&
                      keep_pair(v.scene, b[a], b[c], ga, gc, p.config.scene_tol);
          cuda_query_t q;
          q.kind = cuda_query_kind_e::contact;
          q.first = a;
          q.second = c;
          q.geometry_first = ga;
          q.geometry_second = gc;
          unsigned room = cap - scene_pairs;
          unsigned kept = append_pairs(v, j, keep, q, ground_cap + scene_pairs, contacts, room);
          unsigned written = min(kept, room);
          scene_pairs += written;
          contacts += written;
          if (kept > room) {
            stop(true);
            return;
          }
        }
      }
  for (unsigned n = 0; n < scene.body_count; ++n) {
    if (n == candidate || b[n].tags & 2)
      continue;
    unsigned width = b[candidate].geometry_count,
             total = b[n].geometry_count * width;
    for (unsigned t0 = 0; t0 < total; t0 += 32) {
      unsigned t = t0 + lane, g = width ? t / width : 0, c = width ? t % width : 0;
      bool keep = t < total &&
                  keep_pair(v.scene, b[n], b[candidate], g, c, p.config.candidate_tol);
      cuda_query_t q;
      q.kind = cuda_query_kind_e::contact;
      q.first = n;
      q.second = candidate;
      q.geometry_first = g;
      q.geometry_second = c;
      unsigned room = cap - scene_pairs - candidate_pairs;
      unsigned kept = append_pairs(v, j, keep, q, ground_cap + cap + candidate_pairs,
                                   contacts, room);
      unsigned written = min(kept, room);
      candidate_pairs += written;
      contacts += written;
      if (kept > room) {
        stop(false);
        return;
      }
    }
  }
  if (lane)
    return;
  v.queue.counts[3 * j] = ground;
  v.queue.counts[3 * j + 1] = contacts;
  p.scene_pairs = scene_pairs;
  p.candidate_pairs = candidate_pairs;
  for (int face = 0; face < 4; ++face) {
    cuda_query_t q;
    q.kind = cuda_query_kind_e::box;
    q.first = candidate;
    q.direction[2] = 0;
    q.direction[face / 2] = face % 2 ? 1 : -1;
    q.bound = p.config.has_box_bounds
        ? q.direction[face / 2] * p.config.box_bounds[face]
        : q.direction[face / 2] * p.initial.value[face / 2] + p.config.w_box / 2;
    query(v, j, extra + face, q);
  }
  cuda_query_t lower;
  lower.kind = cuda_query_kind_e::body_support;
  lower.first = candidate;
  lower.direction[2] = -1;
  query(v, j, extra + 4, lower);
  for (unsigned n = 0; n < scene.body_count; ++n)
    if (b[n].tags & 2) {
      cuda_query_t q;
      q.kind = cuda_query_kind_e::hausdorff;
      q.first = n;
      q.second = candidate;
      query(v, j, extra + 5 + n, q);
    }
  v.scene.jobs[j].pair_count = scene_pairs + candidate_pairs;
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
// A block cooperates on selection while retaining the original query order.
// Connectivity unions remain ordered; contact and incidence writes do not.
__device__ void select_graph(pose_view_t v, int j) {
  using Scan = cub::BlockScan<unsigned, 128>;
  using Reduce = cub::BlockReduce<int, 128>;
  __shared__ union {
    Scan::TempStorage scan;
    Reduce::TempStorage reduce;
  } scratch;
  __shared__ int failed;
  auto &p = v.jobs[j];
  auto &job = v.force.jobs[j];
  auto const &scene = v.scene.jobs[j];
  auto *sb = v.scene_bodies + j * v.scene.body_capacity;
  auto *pb = v.bodies + j * v.scene.body_capacity;
  auto *b = v.force.bodies + j * v.force.body_capacity;
  auto e = v.force.contacts + j * v.force.contact_capacity;
  auto *m = v.contacts + j * v.force.contact_capacity;
  auto *f = v.features + j * v.query_capacity;
  auto *q = v.queries + j * v.query_capacity;
  int ground_cap = v.scene.geometry_capacity,
      candidate_start = ground_cap + v.pair_capacity;
  int first_failure = INT_MAX;
  for (int c = threadIdx.x; c < p.scene_pairs + p.candidate_pairs;
       c += blockDim.x) {
    bool candidate = c >= p.scene_pairs;
    int idx = candidate ? candidate_start + c - p.scene_pairs : ground_cap + c;
    float tol = candidate ? p.config.candidate_tol : p.config.scene_tol;
    if (!good(f[idx], candidate) && !separated(f[idx], tol))
      first_failure = min(first_failure, idx);
  }
  int earliest = Reduce(scratch.reduce).Reduce(first_failure, cuda::minimum<int>{});
  if (threadIdx.x == 0) {
    p.contacts = 0;
    if (earliest != INT_MAX) {
      p.failed_query = earliest;
      p.status = 3;
    } else if (p.evals == 1) {
      for (int c = 0; c < p.scene_pairs; ++c) {
        int idx = ground_cap + c;
        if (f[idx].gap < p.config.scene_tol)
          pb[root(pb, q[idx].first)].component = root(pb, q[idx].second);
      }
    }
  }
  __syncthreads();
  if (p.status)
    return;
  if (p.evals == 1)
    for (unsigned n = threadIdx.x; n < scene.body_count; n += blockDim.x)
      pb[n].scene_component = pb[n].component;
  for (int c = threadIdx.x; c < p.candidate_pairs; c += blockDim.x) {
    int idx = candidate_start + c;
    if (f[idx].gap < p.config.candidate_tol)
      atomicExch(&pb[root(pb, q[idx].first)].reachable, 1);
  }
  __syncthreads();
  // Root flags are read-only here: avoid racing a root's identical write
  // against the other members reading it.
  for (unsigned n = threadIdx.x; n < scene.body_count; n += blockDim.x) {
    int r = root(pb, n);
    if (r != n)
      pb[n].reachable = pb[r].reachable;
  }
  __syncthreads();

  unsigned count = 0;
  unsigned slots = scene.geometry_count + p.scene_pairs + p.candidate_pairs;
  for (unsigned base = 0; base < slots; base += blockDim.x) {
    unsigned slot = base + threadIdx.x;
    int idx = 0;
    bool selected = false, bad = false;
    if (slot < scene.geometry_count) {
      // Geometry offsets are packed in body order. Find the owning body
      // without inspecting stale queries for targets or unreachable bodies.
      unsigned lo = 0, hi = scene.body_count;
      while (lo + 1 < hi) {
        unsigned mid = (lo + hi) / 2;
        if (sb[mid].geometry_offset <= slot)
          lo = mid;
        else
          hi = mid;
      }
      unsigned n = lo;
      idx = slot;
      if (!(sb[n].tags & 6) && (n == p.candidate || pb[n].reachable)) {
        bad = !good(f[idx], n == p.candidate);
        selected =
            !bad && (n == p.candidate || f[idx].gap < p.config.scene_tol);
      }
    } else if (slot < scene.geometry_count + p.scene_pairs) {
      idx = ground_cap + slot - scene.geometry_count;
      selected = pb[q[idx].first].reachable && pb[q[idx].second].reachable &&
                 f[idx].gap < p.config.scene_tol;
    } else if (slot < slots) {
      idx = candidate_start + slot - scene.geometry_count - p.scene_pairs;
      selected = f[idx].gap < p.config.candidate_tol;
    }
    if (threadIdx.x == 0)
      failed = blockDim.x;
    unsigned offset, total;
    Scan(scratch.scan).ExclusiveSum(unsigned(selected), offset, total);
    bool full = selected && count + offset >= v.force.contact_capacity;
    // The common path needs no failure reduction beyond this block vote.
    if (__syncthreads_or(bad || full)) {
      if (bad || full)
        atomicMin(&failed, int(threadIdx.x));
      __syncthreads();
    }
    if (selected && threadIdx.x < failed) {
      unsigned c = count + offset;
      auto const &query = q[idx];
      auto &contact = m[c];
      contact = {};
      e[c] = force_contact_t{};
      contact.first = query.first;
      contact.second =
          query.kind == cuda_query_kind_e::ground ? -1 : int(query.second);
      contact.geometry_first = query.geometry_first;
      contact.geometry_second =
          contact.second < 0 ? -1 : int(query.geometry_second);
      contact.query = idx;
      contact.gap = f[idx].gap;
    }
    if (threadIdx.x == failed) {
      p.contacts = count + offset;
      if (bad) {
        p.failed_query = idx;
        p.status = 3;
      } else {
        overflow(v, j, cuda_resource_e::contacts, count + offset + 1,
                 v.force.contact_capacity);
      }
    }
    __syncthreads();
    if (p.status)
      return;
    count += total;
  }
  if (threadIdx.x == 0)
    p.contacts = count;
  // One warp per body ranks its incidences in contact order. Only integer
  // topology is reduced; force reduction order remains exactly unchanged.
  unsigned lane = threadIdx.x & 31;
  for (unsigned n = threadIdx.x / 32; n < scene.body_count;
       n += blockDim.x / 32) {
    unsigned degree = 0;
    for (unsigned base = 0; base < count; base += 32) {
      unsigned c = base + lane;
      bool first = c < count && m[c].first == n;
      bool second = c < count && m[c].second == int(n);
      unsigned mask = __ballot_sync(0xffffffffu, first || second);
      unsigned rank = degree + __popc(mask & ((1u << lane) - 1));
      if (first)
        e[c].first = rank;
      if (second)
        e[c].second = rank;
      degree += __popc(mask);
    }
    if (lane == 0)
      b[n].count = degree;
  }
  __syncthreads();
  unsigned incidences = 0;
  for (unsigned base = 0; base < scene.body_count; base += blockDim.x) {
    unsigned n = base + threadIdx.x, offset, total;
    Scan(scratch.scan)
        .ExclusiveSum(n < scene.body_count ? b[n].count : 0, offset, total);
    if (n < scene.body_count)
      b[n].offset = incidences + offset;
    incidences += total;
    __syncthreads();
  }
  if (incidences > v.force.incidence_capacity) {
    if (threadIdx.x == 0)
      overflow(v, j, cuda_resource_e::incidences, incidences,
               v.force.incidence_capacity);
    return;
  }
  for (unsigned c = threadIdx.x; c < count; c += blockDim.x) {
    e[c].first += b[m[c].first].offset;
    if (m[c].second >= 0)
      e[c].second += b[m[c].second].offset;
  }
  if (threadIdx.x == 0) {
    bool enabled = p.config.force.k_comp != 0;
    for (float x : p.config.force.wrench)
      enabled |= x != 0;
    job.config = p.config.force;
    job.beta_contact = p.config.beta_contact;
    job.beta_consensus = p.config.beta_consensus;
    job.bodies = scene.body_count;
    job.contacts = count;
    job.status = enabled ? 0 : 1;
    v.scene.jobs[j].contact_count = count;
    v.scene.jobs[j].incidence_count = incidences;
    ++p.rebuilds;
  }
}
__device__ unsigned contact_hash(pose_contact_t const &c) {
  unsigned h = 2166136261u;
  for (int x : {c.first, c.second, c.geometry_first, c.geometry_second})
    h = (h ^ static_cast<unsigned>(x)) * 16777619u;
  return h;
}
__device__ bool same_contact(pose_contact_t const &a, pose_contact_t const &b) {
  return a.first == b.first && a.second == b.second &&
         a.geometry_first == b.geometry_first &&
         a.geometry_second == b.geometry_second;
}
// Copy the warm-start state of force iterates, less base's when given;
// geometry is rebuilt each time.
template <class T>
__device__ void copy_state(T &&a, force_incidence_t const &old,
                           force_incidence_t const &base = {}) {
  for (int k = 0; k < 3; ++k) {
    a.force[k] = old.force[k] - base.force[k];
    a.consensus[k] = old.consensus[k] - base.consensus[k];
  }
  for (int k = 0; k < 4; ++k) {
    a.auxiliary[k] = old.auxiliary[k] - base.auxiliary[k];
    a.contact_dual[k] = old.contact_dual[k] - base.contact_dual[k];
  }
}
__global__ void graph(pose_view_t v) {
  int j = blockIdx.x;
  auto &p = v.jobs[j];
  auto &job = v.force.jobs[j];
  // A force solve from an earlier round continues in place.
  if (p.phase && !p.started)
    return;
  if (threadIdx.x == 0)
    for (int s = 0; s < v.cases; ++s) {
      auto &slot = v.force.jobs[s * v.scene.batch + j];
      slot = {};
      slot.status = 4;
    }
  if (p.status || !p.started)
    return;
  int cases = p.config.k_robust > 0 ? 1 + robust_cases : 1;
  auto const &scene = v.scene.jobs[j];
  auto *sb = v.scene_bodies + j * v.scene.body_capacity;
  auto *pb = v.bodies + j * v.scene.body_capacity;
  auto *b = v.force.bodies + j * v.force.body_capacity;
  auto e = v.force.contacts + j * v.force.contact_capacity;
  auto inc = v.force.incidences + j * v.force.incidence_capacity;
  auto *m = v.contacts + j * v.force.contact_capacity;
  auto *warm = v.warm + j * v.force.contact_capacity;
  auto table_size = 2 * v.force.contact_capacity;
  auto *lookup = v.warm_lookup + j * table_size;
  // Each ground geometry / oriented geometry pair contributes at most one
  // contact. The unique key permits independent warm matching without a used
  // flag. Witness displacement and normal checks still gate reuse below.
  for (int c = threadIdx.x; c < p.contacts; c += blockDim.x)
    warm[c].contact = m[c];
  for (int s = 0; s < cases; ++s) {
    auto slot = s * v.scene.batch + j;
    auto es = v.force.contacts + slot * v.force.contact_capacity;
    auto is = v.force.incidences + slot * v.force.incidence_capacity;
    auto *ws = v.warm + slot * v.force.contact_capacity;
    for (int c = threadIdx.x; c < p.contacts; c += blockDim.x) {
      for (int k = 0; k < 3; ++k)
        ws[c].representative[k] = es[c].representative[k];
      ws[c].incidence[0] = is[es[c].first];
      if (es[c].second >= 0)
        ws[c].incidence[1] = is[es[c].second];
    }
  }
  for (unsigned n = threadIdx.x; n < scene.body_count; n += blockDim.x) {
    pb[n].component = p.evals == 1 ? int(n) : pb[n].scene_component;
    pb[n].reachable = 0;
    b[n] = {};
    b[n].mass = pb[n].mass;
    b[n].boundary = (sb[n].tags & 6) != 0;
    b[n].candidate = n == p.candidate;
  }
  for (std::size_t c = threadIdx.x; c < table_size; c += blockDim.x)
    lookup[c] = -1;
  if (threadIdx.x == 0)
    p.old_contacts = p.contacts;
  __syncthreads();
  for (int c = threadIdx.x; c < p.old_contacts; c += blockDim.x) {
    auto slot = contact_hash(warm[c].contact) % table_size;
    while (atomicCAS(lookup + slot, -1, c) != -1)
      slot = (slot + 1) % table_size;
  }
  __syncthreads();
  select_graph(v, j);
  __syncthreads();
  if (p.status)
    return;
  bool enabled = p.config.force.k_comp != 0;
  for (float x : p.config.force.wrench)
    enabled |= x != 0;
  for (int c = threadIdx.x; c < p.contacts; c += blockDim.x) {
    auto &contact = m[c];
    auto const &f = v.features[j * v.query_capacity + contact.query];
    vec_t n = contact.second < 0 ? vec(0, 0, 1)
                                 : vec(f.normal[0], f.normal[1], f.normal[2]);
    auto R = frame(n);
    for (int k = 0; k < 9; ++k)
      contact.rotation[k] = R.v[k];
    for (int k = 0; k < 3; ++k) {
      contact.normal[k] = n(k);
      contact.point[0][k] = f.point_first[k];
      contact.point[1][k] = f.point_second[k];
    }
    auto *bodies = v.scene_bodies + j * v.scene.body_capacity;
    float mu = v.scene.models[bodies[contact.first].model]
                   .geometries[contact.geometry_first]
                   .friction;
    float other = contact.second < 0
                      ? 2.f
                      : v.scene.models[bodies[contact.second].model]
                            .geometries[contact.geometry_second]
                            .friction;
    e[c].friction = mu + other > 0 ? 2 * mu * other / (mu + other) : 0;
    int best = -1;
    auto slot = contact_hash(contact) % table_size;
    while (lookup[slot] >= 0) {
      int old = lookup[slot];
      if (same_contact(contact, warm[old].contact)) {
        best = old;
        break;
      }
      slot = (slot + 1) % table_size;
    }
    if (best >= 0) {
      auto const &previous = warm[best].contact;
      float distance = 0;
      for (int side = 0; side < (contact.second < 0 ? 1 : 2); ++side)
        for (int k = 0; k < 3; ++k) {
          float dp = contact.point[side][k] - previous.point[side][k];
          float dn = contact.normal[k] - previous.normal[k];
          distance += dp * dp + 1e-4f * dn * dn;
        }
      if (distance > (contact.second < 0 ? 1 : 2) * .05f * .05f ||
          !isfinite(distance))
        best = -1;
    }
    for (int side = 0; side < (contact.second < 0 ? 1 : 2); ++side) {
      int n = side ? contact.second : contact.first,
          slot = side ? e[c].second : e[c].first;
      auto a = inc[slot];
      a = force_incidence_t{};
      a.body = n;
      a.pair = contact.second >= 0;
      float gap = fmaxf(0.f, contact.gap - p.config.eps_comp);
      a.gap_sq = n == p.candidate ? gap * gap : 0;
      a.base = (a.pair ? .5f : 1.f) * p.config.force.rho +
               p.config.force.k_comp * a.gap_sq;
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
      // A load case holds its offset from the nominal solution at the
      // previous evaluation; robust_start adds the new nominal solution.
      for (int s = 1; s < cases; ++s) {
        auto slot_s = s * v.scene.batch + j;
        force_incidence_t x = a;
        if (enabled && best >= 0)
          copy_state(x,
                     v.warm[slot_s * v.force.contact_capacity + best]
                         .incidence[side],
                     warm[best].incidence[side]);
        v.force.incidences[slot_s * v.force.incidence_capacity + slot] = x;
      }
      if (enabled && best >= 0)
        copy_state(a, warm[best].incidence[side]);
    }
    for (int s = 1; s < cases; ++s) {
      auto slot = s * v.scene.batch + j;
      force_contact_t x = e[c];
      if (enabled && best >= 0)
        for (int k = 0; k < 3; ++k)
          x.representative[k] =
              v.warm[slot * v.force.contact_capacity + best].representative[k] -
              warm[best].representative[k];
      v.force.contacts[slot * v.force.contact_capacity + c] = x;
    }
    if (enabled && best >= 0)
      for (int k = 0; k < 3; ++k)
        e[c].representative[k] = warm[best].representative[k];
  }
  // Load cases push the candidate by robust_load times its weight. Without
  // candidate contacts there is nothing to redistribute, and they stay off.
  float push = p.config.robust_load * pb[p.candidate].mass * p.config.force.gravity;
  for (int s = 1; s < cases; ++s) {
    auto slot = s * v.scene.batch + j;
    auto *bs = v.force.bodies + slot * v.force.body_capacity;
    for (unsigned n = threadIdx.x; n < scene.body_count; n += blockDim.x) {
      bs[n] = b[n];
      if (n == p.candidate)
        bs[n].load[(s - 1) / 2] = s % 2 ? push : -push;
    }
    if (threadIdx.x == 0 && enabled && b[p.candidate].count) {
      v.force.jobs[slot] = job;
      v.force.jobs[slot].status = 5;
    }
  }
}
// Starts each waiting load case from the solved nominal solution plus its
// offset: the pose step moves both solutions alike. One block per case.
__global__ void robust_start(pose_view_t v) {
  int j = blockIdx.x, s = 1 + blockIdx.y;
  auto slot = s * v.scene.batch + j;
  auto &job = v.force.jobs[slot];
  auto status = v.force.jobs[j].status;
  if (job.status != 5 || (status != 1 && status != 2))
    return;
  auto e = v.force.contacts + j * v.force.contact_capacity;
  auto es = v.force.contacts + slot * v.force.contact_capacity;
  auto inc = v.force.incidences + j * v.force.incidence_capacity;
  auto is = v.force.incidences + slot * v.force.incidence_capacity;
  for (int c = threadIdx.x; c < job.contacts; c += blockDim.x) {
    for (int k = 0; k < 3; ++k)
      es[c].representative[k] += e[c].representative[k];
    for (int side = 0; side < (e[c].second < 0 ? 1 : 2); ++side) {
      int n = side ? e[c].second : e[c].first;
      auto a = is[n];
      force_incidence_t const nominal = inc[n];
      for (int k = 0; k < 3; ++k) {
        a.force[k] += nominal.force[k];
        a.consensus[k] += nominal.consensus[k];
      }
      for (int k = 0; k < 4; ++k) {
        a.auxiliary[k] += nominal.auxiliary[k];
        a.contact_dual[k] += nominal.contact_dual[k];
      }
    }
  }
  // Every thread has read the status before it changes.
  __syncthreads();
  if (threadIdx.x == 0)
    job.status = 0;
}
// After the force solves of a round, scenes whose solve stopped finish their
// evaluation this round; the rest keep solving in the next.
__global__ void force_stage(pose_view_t v) {
  unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= v.scene.batch)
    return;
  auto &p = v.jobs[j];
  p.ready = p.phase && v.force.jobs[j].status != 0;
  if (p.ready)
    p.phase = 0;
}
} // namespace
void pose_force_stage(pose_view_t v, cudaStream_t stream) {
  force_stage<<<(v.scene.batch + 127) / 128, 128, 0, stream>>>(v);
}
void pose_queries(pose_view_t v, cudaStream_t stream) {
  queries<<<v.scene.batch, 32, 0, stream>>>(v);
}
void pose_graph(pose_view_t v, cudaStream_t stream) {
  graph<<<v.scene.batch, 128, 0, stream>>>(v);
}
void pose_robust_start(pose_view_t v, cudaStream_t stream) {
  robust_start<<<dim3(v.scene.batch, v.cases - 1), 128, 0, stream>>>(v);
}
} // namespace stacking_core::cuda_detail
