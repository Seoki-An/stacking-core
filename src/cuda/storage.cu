#include "storage.cuh"
#include <stdexcept>
#include <string>
namespace stacking_core::cuda_detail {
namespace {
void check(cudaError_t error) {
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}
__global__ void reset_counts(cuda_job_t* jobs, std::size_t count) {
  auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    jobs[index].pair_count = 0;
    jobs[index].contact_count = 0;
    jobs[index].incidence_count = 0;
  }
}
} // namespace
void reset_storage(storage_view_t v, cudaStream_t stream) {
  check(cudaMemsetAsync(v.pairs, 0, v.batch * v.pair_capacity * sizeof(cuda_pair_t),
                        stream));
  check(cudaMemsetAsync(v.contacts, 0,
                        v.batch * v.contact_capacity * sizeof(cuda_contact_t), stream));
  check(cudaMemsetAsync(v.incidences, 0,
                        v.batch * v.incidence_capacity * sizeof(cuda_incidence_t),
                        stream));
  reset_counts<<<static_cast<unsigned int>((v.batch + 127) / 128), 128, 0, stream>>>(
      v.jobs, v.batch);
  check(cudaGetLastError());
}
} // namespace stacking_core::cuda_detail
