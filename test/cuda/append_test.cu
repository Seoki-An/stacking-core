#include "../../src/cuda/storage.cuh"
#include <stdexcept>
#include <vector>

namespace {
using namespace stacking_core;
void check(cudaError_t error) {
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}
__global__ void append(cuda_job_t* jobs, unsigned* data, unsigned cap,
                       cuda_resource_e resource) {
  auto& job = jobs[blockIdx.x];
  auto& count = resource == cuda_resource_e::pairs      ? job.pair_count
                : resource == cuda_resource_e::contacts ? job.contact_count
                                                        : job.incidence_count;
  unsigned index = cuda_detail::reserve_slot(job, count, cap, resource);
  if (index != UINT32_MAX)
    data[blockIdx.x * (cap + 1) + index] = 1;
}
} // namespace
void test_device_append() {
  constexpr unsigned cap = 8;
  cuda_job_t* jobs = nullptr;
  unsigned* data = nullptr;
  check(cudaMalloc(reinterpret_cast<void**>(&jobs), 2 * sizeof(cuda_job_t)));
  try {
    check(
        cudaMalloc(reinterpret_cast<void**>(&data), 2 * (cap + 1) * sizeof(unsigned)));
    for (auto resource : {cuda_resource_e::pairs, cuda_resource_e::contacts,
                          cuda_resource_e::incidences}) {
      for (unsigned threads : {cap, 256u}) {
        cuda_job_t initial[2];
        initial[0].status = cuda_status_e::ready;
        check(cudaMemcpy(jobs, initial, sizeof(initial), cudaMemcpyHostToDevice));
        check(cudaMemset(data, 0, 2 * (cap + 1) * sizeof(unsigned)));
        append<<<2, threads>>>(jobs, data, cap, resource);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        cuda_job_t result[2];
        unsigned contents[2 * (cap + 1)];
        check(cudaMemcpy(result, jobs, sizeof(result), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(contents, data, sizeof(contents), cudaMemcpyDeviceToHost));
        auto count = resource == cuda_resource_e::pairs ? result[0].pair_count
                     : resource == cuda_resource_e::contacts
                         ? result[0].contact_count
                         : result[0].incidence_count;
        if (count != cap || contents[cap] != 0 ||
            result[1].status != cuda_status_e::inactive)
          throw std::runtime_error(
              "device append crossed capacity or touched an inactive job");
        for (unsigned i = 0; i < cap; ++i)
          if (contents[i] != 1)
            throw std::runtime_error("device append lost a reserved slot");
        for (unsigned i = cap + 1; i < 2 * (cap + 1); ++i)
          if (contents[i])
            throw std::runtime_error("inactive job wrote topology data");
        if (threads == cap && result[0].status != cuda_status_e::ready)
          throw std::runtime_error("exact-capacity append should succeed");
        if (threads > cap &&
            (result[0].status != cuda_status_e::capacity_overflow ||
             result[0].resource != resource || result[0].required != cap + 1))
          throw std::runtime_error("device overflow must invalidate the entire job");
      }
    }
  } catch (...) {
    cudaFree(data);
    cudaFree(jobs);
    throw;
  }
  check(cudaFree(data));
  check(cudaFree(jobs));
}
