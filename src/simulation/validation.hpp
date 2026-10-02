#pragma once
#include <cmath>
#include <stacking_core/simulation/types.hpp>
#include <stdexcept>
namespace stacking_core::simulation_detail {
inline void validate_solver_config(simulation_solver_config_t const &config) {
  if (!std::isfinite(config.constraint_scale_reference) ||
      config.constraint_scale_reference <= 0.0 ||
      !std::isfinite(config.beta_init) || config.beta_init <= 0.0 ||
      !std::isfinite(config.beta_min) || config.beta_min <= 0.0 ||
      !std::isfinite(config.beta_max) || config.beta_max < config.beta_min ||
      config.beta_update_interval <= 0 || config.max_iters <= 0 ||
      !std::isfinite(config.tol_abs) || config.tol_abs < 0.0 ||
      !std::isfinite(config.tol_rel) || config.tol_rel < 0.0 ||
      config.stagnation_window < 0 || !std::isfinite(config.stagnation_tol) ||
      config.stagnation_tol < 0.0 ||
      !std::isfinite(config.stagnation_min_metric) ||
      config.stagnation_min_metric < 0.0 ||
      !std::isfinite(config.stagnation_headroom) ||
      config.stagnation_headroom < 1.0 ||
      !std::isfinite(config.stagnation_max_metric) ||
      config.stagnation_max_metric < 0.0) {
    throw std::invalid_argument("invalid simulation solver configuration");
  }
}

} // namespace stacking_core::simulation_detail
