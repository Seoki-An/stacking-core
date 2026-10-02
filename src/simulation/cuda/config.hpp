#pragma once
#include "../validation.hpp"
#include "constraint.cuh"
#include <cmath>
namespace stacking_core::cuda_detail {
inline float scalar(double x) {
  float value = static_cast<float>(x);
  if (!std::isfinite(x) || !std::isfinite(value))
    throw std::invalid_argument("CUDA simulation input is not finite FP32");
  return value;
}
inline float positive(double x) {
  auto value = scalar(x);
  if (!(value > 0))
    throw std::invalid_argument(
        "CUDA simulation positive value underflows FP32");
  return value;
}
inline constraint_config_t
pack_constraint_config(simulation_solver_config_t const &c) {
  simulation_detail::validate_solver_config(c);
  return {scalar(c.tol_abs),
          scalar(c.tol_rel),
          positive(c.beta_min),
          positive(c.beta_max),
          scalar(c.stagnation_tol),
          scalar(c.stagnation_min_metric),
          scalar(c.stagnation_headroom),
          scalar(c.stagnation_max_metric),
          c.max_iters,
          c.beta_update_interval,
          c.stagnation_window};
}
} // namespace stacking_core::cuda_detail
