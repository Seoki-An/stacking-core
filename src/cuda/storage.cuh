#pragma once
#include <cstddef>
#include <cuda_runtime.h>
#include <stacking_core/cuda/packed.hpp>

namespace stacking_core::cuda_detail {
struct model_view_t {
  cuda_model_t const* model = nullptr;
  cuda_geometry_t const* geometries = nullptr;
  double const* node_x = nullptr;
  double const* node_y = nullptr;
  double const* node_z = nullptr;
};
struct storage_view_t {
  cuda_job_t* jobs;
  cuda_pair_t* pairs;
  cuda_contact_t* contacts;
  cuda_incidence_t* incidences;
  std::size_t batch, pair_capacity, contact_capacity, incidence_capacity;
};
void reset_storage(storage_view_t view, cudaStream_t stream);

#ifdef __CUDACC__
// The counter never exceeds capacity. Once overflow is observed the whole job
// is invalid, even if other threads already wrote valid entries. Callers must
// check the returned index before any write; no truncated solve is admissible.
__device__ inline std::uint32_t reserve_slot(cuda_job_t& job, std::uint32_t& count,
                                             std::uint32_t capacity,
                                             cuda_resource_e resource) {
  constexpr auto invalid = UINT32_MAX;
  auto* status = reinterpret_cast<unsigned int*>(&job.status);
  if (atomicAdd(status, 0u) != static_cast<unsigned int>(cuda_status_e::ready))
    return invalid;
  auto* counter = reinterpret_cast<unsigned int*>(&count);
  auto current = atomicAdd(counter, 0u);
  while (current < capacity) {
    auto previous = atomicCAS(counter, current, current + 1);
    if (previous == current)
      return current;
    current = previous;
  }
  if (atomicCAS(status, static_cast<unsigned int>(cuda_status_e::ready),
                static_cast<unsigned int>(cuda_status_e::capacity_overflow)) ==
      static_cast<unsigned int>(cuda_status_e::ready)) {
    job.resource = resource;
    job.required = static_cast<std::uint64_t>(capacity) + 1;
    job.capacity = capacity;
  }
  return invalid;
}
#endif
} // namespace stacking_core::cuda_detail
