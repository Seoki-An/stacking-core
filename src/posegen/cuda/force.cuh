#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
namespace stacking_core::cuda_detail {
struct force_config_t {
  float wrench[36] = {}, rho = 0, k_comp = 0, eps = 0, gravity = 0;
  float tol_abs = 0, tol_rel = 0;
  int max_iters = 0, interval = 1;
};
struct force_job_t {
  force_config_t config;
  int bodies = 0, contacts = 0;
  // 0 active, 1 converged, 2 iteration limit, 3 numerical failure, 4 invalid,
  // 5 waiting to start (posegen load cases).
  int status = 4, iters = 0, dirty = 1, beta_updates = 0, factorizations = 0;
  float beta_contact = 0, beta_consensus = 0, primal = 0, dual = 0;
  float c_feq = 0, c_comp = 0, c_reg = 0, cone_violation = 0;
};
struct force_body_t {
  int offset = 0, count = 0, boundary = 0, candidate = 0;
  float mass = 0, lu[36] = {}, wrench[6] = {};
  // External wrench besides gravity, as in the CPU force graph's node load.
  float load[6] = {};
  int piv[6] = {}, failed = 0;
  float dual = 0, scale = 0, c_feq = 0, c_comp = 0, c_reg = 0;
};
struct force_incidence_t {
  int body = 0, pair = 0;
  float jac[18] = {}, gap_sq = 0, base = 0, inv = 0;
  float force[3] = {}, consensus[3] = {}, auxiliary[4] = {},
        contact_dual[4] = {};
  float rhs[3] = {}, q[3] = {};
};
// A tile holds the same incidence state with adjacent values of each field.
// The AoS value type above remains useful for infrequent warm-state snapshots.
constexpr std::size_t force_tile = 32;
inline std::size_t force_blocks(std::size_t count) {
  return count / force_tile + (count % force_tile != 0);
}
struct force_incidence_block_t {
  int body[force_tile] = {};
  int pair[force_tile] = {};
  float gap_sq[force_tile] = {};
  float base[force_tile] = {};
  float inv[force_tile] = {};
  float jac[18 * force_tile] = {};
  float force[3 * force_tile] = {};
  float consensus[3 * force_tile] = {};
  float auxiliary[4 * force_tile] = {};
  float contact_dual[4 * force_tile] = {};
  float rhs[3 * force_tile] = {};
  float q[3 * force_tile] = {};
};
static_assert(sizeof(force_incidence_block_t) ==
              force_tile * sizeof(force_incidence_t));
struct force_array_ref_t {
  float *data;
  __host__ __device__ float &operator[](int k) const {
    return data[k * force_tile];
  }
};
struct force_incidence_ref_t {
  int &body;
  int &pair;
  float &gap_sq;
  float &base;
  float &inv;
  force_array_ref_t jac;
  force_array_ref_t force;
  force_array_ref_t consensus;
  force_array_ref_t auxiliary;
  force_array_ref_t contact_dual;
  force_array_ref_t rhs;
  force_array_ref_t q;
  __host__ __device__ void operator=(force_incidence_t const &value) const {
    body = value.body;
    pair = value.pair;
    gap_sq = value.gap_sq;
    base = value.base;
    inv = value.inv;
    for (int k = 0; k < 18; ++k)
      jac[k] = value.jac[k];
    for (int k = 0; k < 3; ++k)
      force[k] = value.force[k];
    for (int k = 0; k < 3; ++k)
      consensus[k] = value.consensus[k];
    for (int k = 0; k < 4; ++k)
      auxiliary[k] = value.auxiliary[k];
    for (int k = 0; k < 4; ++k)
      contact_dual[k] = value.contact_dual[k];
    for (int k = 0; k < 3; ++k)
      rhs[k] = value.rhs[k];
    for (int k = 0; k < 3; ++k)
      q[k] = value.q[k];
  }
  __host__ __device__ operator force_incidence_t() const {
    force_incidence_t value;
    value.body = body;
    value.pair = pair;
    value.gap_sq = gap_sq;
    value.base = base;
    value.inv = inv;
    for (int k = 0; k < 18; ++k)
      value.jac[k] = jac[k];
    for (int k = 0; k < 3; ++k)
      value.force[k] = force[k];
    for (int k = 0; k < 3; ++k)
      value.consensus[k] = consensus[k];
    for (int k = 0; k < 4; ++k)
      value.auxiliary[k] = auxiliary[k];
    for (int k = 0; k < 4; ++k)
      value.contact_dual[k] = contact_dual[k];
    for (int k = 0; k < 3; ++k)
      value.rhs[k] = rhs[k];
    for (int k = 0; k < 3; ++k)
      value.q[k] = q[k];
    return value;
  }
};
struct force_incidences_t {
  force_incidence_block_t *data;
  std::size_t offset = 0;
  __host__ __device__ force_incidence_ref_t operator[](std::size_t i) const {
    i += offset;
    auto &b = data[i / force_tile];
    auto lane = i % force_tile;
    return {b.body[lane],         b.pair[lane],
            b.gap_sq[lane],       b.base[lane],
            b.inv[lane],          {&b.jac[lane]},
            {&b.force[lane]},     {&b.consensus[lane]},
            {&b.auxiliary[lane]}, {&b.contact_dual[lane]},
            {&b.rhs[lane]},       {&b.q[lane]}};
  }
  __host__ __device__ force_incidences_t operator+(std::size_t i) const {
    return {data, offset + i};
  }
};
struct force_contact_t {
  int first = 0, second = -1;
  float friction = 0, representative[3] = {}, multiplier = 0;
  float primal = 0, primal_scale = 0, dual_scale = 0, violation = 0;
  int failed = 0;
};
// Contact lanes access the same field in adjacent slots of a tile.
struct force_contact_block_t {
  int first[force_tile] = {};
  int second[force_tile] = {};
  float friction[force_tile] = {};
  float multiplier[force_tile] = {};
  float primal[force_tile] = {};
  float primal_scale[force_tile] = {};
  float dual_scale[force_tile] = {};
  float violation[force_tile] = {};
  int failed[force_tile] = {};
  float representative[3 * force_tile] = {};
  __host__ __device__ force_contact_block_t() {
    for (auto &index : second)
      index = -1;
  }
};
static_assert(sizeof(force_contact_block_t) ==
              force_tile * sizeof(force_contact_t));
struct force_contact_ref_t {
  int &first;
  int &second;
  float &friction;
  float &multiplier;
  float &primal;
  float &primal_scale;
  float &dual_scale;
  float &violation;
  int &failed;
  force_array_ref_t representative;
  __host__ __device__ void operator=(force_contact_t const &value) const {
    first = value.first;
    second = value.second;
    friction = value.friction;
    multiplier = value.multiplier;
    primal = value.primal;
    primal_scale = value.primal_scale;
    dual_scale = value.dual_scale;
    violation = value.violation;
    failed = value.failed;
    for (int k = 0; k < 3; ++k)
      representative[k] = value.representative[k];
  }
  __host__ __device__ operator force_contact_t() const {
    force_contact_t value;
    value.first = first;
    value.second = second;
    value.friction = friction;
    value.multiplier = multiplier;
    value.primal = primal;
    value.primal_scale = primal_scale;
    value.dual_scale = dual_scale;
    value.violation = violation;
    value.failed = failed;
    for (int k = 0; k < 3; ++k)
      value.representative[k] = representative[k];
    return value;
  }
};
struct force_contacts_t {
  force_contact_block_t *data;
  std::size_t offset = 0;
  __host__ __device__ force_contact_ref_t operator[](std::size_t i) const {
    i += offset;
    auto &b = data[i / force_tile];
    auto lane = i % force_tile;
    return {b.first[lane],      b.second[lane],
            b.friction[lane],   b.multiplier[lane],
            b.primal[lane],     b.primal_scale[lane],
            b.dual_scale[lane], b.violation[lane],
            b.failed[lane],     {&b.representative[lane]}};
  }
  __host__ __device__ force_contacts_t operator+(std::size_t i) const {
    return {data, offset + i};
  }
};
struct force_view_t {
  force_job_t *jobs;
  force_body_t *bodies;
  force_contacts_t contacts;
  force_incidences_t incidences;
  std::size_t batch, body_capacity, contact_capacity, incidence_capacity;
  // Optional scene indirection for posegen. Numerical state stays in its slot.
  unsigned *active_jobs = nullptr;
  unsigned *active_count = nullptr;
};
// Small active batches use one block per scene for an entire sweep group.
constexpr std::size_t force_tail_limit = 64;
void force_tail(force_view_t view, cudaStream_t stream, std::size_t slots,
                int sweeps);
void force_sweep(force_view_t view, cudaStream_t stream, std::size_t slots = 0);
void force_finish(force_view_t view, cudaStream_t stream);
} // namespace stacking_core::cuda_detail
