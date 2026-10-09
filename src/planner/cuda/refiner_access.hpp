#pragma once
#include "refiner.hpp"

#include <stacking_core/planner/cuda_grasp_refiner.hpp>

namespace stacking_core {
// Test access: one device evaluation per grasp, as the seed evaluation of
// CudaGraspRefiner::refine.
struct cuda_grasp_refiner_access_t {
  [[nodiscard]] static std::vector<cuda_detail::grasp_device_evaluation_t>
  evaluate(CudaGraspRefiner& refiner, grasp_problem_t const& problem,
           std::span<grasp_t const> grasps, grasp_generation_config_t const& config);
};
} // namespace stacking_core
