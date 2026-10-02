#include "../../src/simulation/cuda/contact.cuh"
#include <cmath>
#include <stacking_core/contact/limit_surface_4d.hpp>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
struct case_t {
  float impulse[4], mu, torsion, ratio, result[4], coefficient;
};
__global__ void evaluate(case_t *data, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  auto &c = data[i];
  for (int r = 0; r < 4; ++r)
    c.result[r] = c.impulse[r];
  stacking_core::cuda_detail::project_limit(c.result, c.mu, c.torsion, 20,
                                            1e-5f, .01f);
  c.coefficient =
      stacking_core::cuda_detail::torsion_coefficient(c.mu, 1, c.ratio);
}
void check(cudaError_t error) {
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace
void check_simulation_math() {
  std::vector<case_t> data;
  for (float mu : {0.f, .1f, .6f, 2.f})
    for (float torsion : {0.f, 1e-16f, .001f, .1f, 1.f})
      for (float ratio : {0.f, 1e-5f, .01f, .5f, 1.f})
        for (float normal : {-1.f, 0.f, .3f, 2.f})
          for (float tangent : {0.f, .2f, 2.f})
            data.push_back({{tangent, -tangent * .7f, normal, .13f},
                            mu,
                            torsion,
                            ratio,
                            {},
                            {}});
  case_t *device = nullptr;
  check(cudaMalloc(&device, data.size() * sizeof(case_t)));
  try {
    check(cudaMemcpy(device, data.data(), data.size() * sizeof(case_t),
                     cudaMemcpyHostToDevice));
    evaluate<<<(data.size() + 127) / 128, 128>>>(device, data.size());
    check(cudaGetLastError());
    check(cudaMemcpy(data.data(), device, data.size() * sizeof(case_t),
                     cudaMemcpyDeviceToHost));
    for (auto const &c : data) {
      stacking_core::Vector4 v(c.impulse[0], c.impulse[1], c.impulse[2],
                               c.impulse[3]);
      auto ref =
          stacking_core::project_limit_surface_impulse(v, c.mu, c.torsion);
      for (int r = 0; r < 4; ++r)
        if (!std::isfinite(c.result[r]) ||
            std::abs(c.result[r] - ref[r]) > 3e-5 * (1 + std::abs(ref[r])))
          throw std::runtime_error("4D projection mismatch");
      auto coefficient =
          stacking_core::torsional_friction_coefficient(c.mu, {1, c.ratio});
      if (std::abs(c.coefficient - coefficient) > 2e-6 * (1 + coefficient))
        throw std::runtime_error("elliptic integral mismatch");
    }
  } catch (...) {
    cudaFree(device);
    throw;
  }
  check(cudaFree(device));
}
