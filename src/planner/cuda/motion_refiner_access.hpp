#pragma once
#include "../motion_detail.hpp"
#include "motion_refiner.hpp"

#include <stacking_core/planner/cuda_motion_solver.hpp>

namespace stacking_core {
// Test access: one device evaluation of each segment's initial path, through
// the device queries and culling, without multipliers.
struct cuda_motion_solver_access_t {
  [[nodiscard]] static std::vector<cuda_detail::motion_device_evaluation_t>
  evaluate(CudaMotionSolver& solver, motion_request_t const& request,
           std::span<motion_detail::segment_setup_t const> setups);
};
} // namespace stacking_core
