#include "../../src/simulation/cuda/contact.cuh"
#include "../../src/simulation/cuda/separation.cuh"
#include <cmath>
#include <array>
#include <stacking_core/contact/limit_surface_4d.hpp>
#include <stacking_core/contact/limit_surface_6d.hpp>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
__global__ void separation_checks(int *passed) {
  using namespace stacking_core;
  using cuda_detail::support_separated;
  cuda_query_result_t q;
  q.termination = cuda_termination_e::iteration_limit;
  q.normal[0] = 1;
  q.point_second[0] = .25f;
  q.gap = .25f;
  bool ok = support_separated(q, .01f, 1.f);
  q.normal[0] = 2; // Normalization must not inflate the projection.
  ok = ok && !support_separated(q, .3f, 1.f);
  q.normal[0] = 1;
  q.point_second[0] = .0100001f; // Within rounding allowance of the margin.
  ok = ok && !support_separated(q, .01f, 1.f);
  q.point_second[0] = 0;
  q.point_second[1] = 10;
  q.gap = 10; // Euclidean witness distance cannot prove separation.
  ok = ok && !support_separated(q, .01f, 1.f);
  q.point_second[0] = -.2f;
  ok = ok && !support_separated(q, .01f, 1.f);
  q.point_second[0] = .25f;
  q.point_second[1] = 0;
  ok = ok && !support_separated(q, .01f, 1e6f);
  q.status = cuda_query_status_e::nonfinite;
  ok = ok && !support_separated(q, .01f, 1.f);
  q.status = cuda_query_status_e::ill_conditioned;
  ok = ok && support_separated(q, .01f, 1.f);
  q.normal[0] = 0;
  ok = ok && !support_separated(q, .01f, 1.f);
  q.normal[0] = 1;
  q.point_second[0] = nanf("");
  ok = ok && !support_separated(q, .01f, 1.f);
  *passed = ok;
}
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
struct case6_t {
  float impulse[6], mu, torsion, semi[2], result[6];
};
__global__ void evaluate6(case6_t *data, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  auto &c = data[i];
  for (int r = 0; r < 6; ++r)
    c.result[r] = c.impulse[r];
  stacking_core::cuda_detail::project_limit_6d(c.result, c.mu, c.torsion,
                                               c.semi[0], c.semi[1], 20, 1e-5f,
                                               .01f);
}
void check(cudaError_t error) {
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace
void check_simulation_math() {
  int *passed = nullptr, host_passed = 0;
  check(cudaMalloc(&passed, sizeof(int)));
  separation_checks<<<1, 1>>>(passed);
  check(cudaGetLastError());
  check(cudaMemcpy(&host_passed, passed, sizeof(int), cudaMemcpyDeviceToHost));
  check(cudaFree(passed));
  if (!host_passed)
    throw std::runtime_error("support separation guard mismatch");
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

  std::vector<case6_t> data6;
  for (float mu : {0.f, .6f})
    for (float torsion : {0.f, .1f})
      for (auto semi : {std::array<float, 2>{0, 0}, {0, .5f}, {.5f, .5f},
                        {2, .5f}, {1e-3f, 1e-3f}, {1, 1e-3f}})
        for (float normal : {-1.f, .3f, 2.f})
          for (auto moment : {std::array<float, 2>{0, 0}, {.1f, -.05f},
                              {3, 1}, {-2, 5}, {-.43f, -902}})
            for (float tangent : {0.f, 2.f})
              data6.push_back({{tangent, -tangent * .7f, normal, .13f,
                                moment[0], moment[1]},
                               mu,
                               torsion,
                               {semi[0], semi[1]},
                               {}});
  case6_t *device6 = nullptr;
  check(cudaMalloc(&device6, data6.size() * sizeof(case6_t)));
  try {
    check(cudaMemcpy(device6, data6.data(), data6.size() * sizeof(case6_t),
                     cudaMemcpyHostToDevice));
    evaluate6<<<(data6.size() + 127) / 128, 128>>>(device6, data6.size());
    check(cudaGetLastError());
    check(cudaMemcpy(data6.data(), device6, data6.size() * sizeof(case6_t),
                     cudaMemcpyDeviceToHost));
    for (auto const &c : data6) {
      stacking_core::Vector6 v;
      for (int r = 0; r < 6; ++r)
        v[r] = c.impulse[r];
      auto ref = stacking_core::project_limit_surface_6d_impulse(
          v, c.mu, c.torsion, {c.semi[0], c.semi[1]});
      for (int r = 0; r < 6; ++r)
        if (!std::isfinite(c.result[r]) ||
            std::abs(c.result[r] - ref[r]) > 3e-5 * (1 + std::abs(ref[r])))
          throw std::runtime_error("6D projection mismatch");
    }
  } catch (...) {
    cudaFree(device6);
    throw;
  }
  check(cudaFree(device6));
}
