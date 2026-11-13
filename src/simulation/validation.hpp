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

inline void validate_simulation_config(simulation_config_t const &config) {
  if (!config.gravity.allFinite() || !std::isfinite(config.damping) ||
      config.damping < 0.0 ||
      (config.linear_damping && (!std::isfinite(*config.linear_damping) || *config.linear_damping < 0.0)) ||
      (config.angular_damping && (!std::isfinite(*config.angular_damping) || *config.angular_damping < 0.0)) ||
      !std::isfinite(config.contact.error_reduction_ratio) ||
      config.contact.error_reduction_ratio < 0.0 ||
      config.contact.error_reduction_ratio > 1.0 ||
      !std::isfinite(config.contact.detection_margin) ||
      config.contact.detection_margin < 0.0 ||
      !std::isfinite(config.contact.patch_eps) ||
      config.contact.patch_eps <= 0.0 ||
      !std::isfinite(config.contact.patch_damping) ||
      config.contact.patch_damping < 0.0 ||
      config.contact.projection.max_iters <= 0 ||
      !std::isfinite(config.contact.projection.tol) ||
      config.contact.projection.tol <= 0.0 ||
      !std::isfinite(config.contact.projection.friction_ratio_thresh) ||
      config.contact.projection.friction_ratio_thresh < 0.0) {
    throw std::invalid_argument("invalid simulation configuration");
  }
  for (auto const &[id, ratio] : config.contact.body_error_reduction_ratio) {
    (void)id;
    if (!std::isfinite(ratio) || ratio < 0.0 || ratio > 1.0) {
      throw std::invalid_argument("invalid per-body error reduction ratio");
    }
  }
}

} // namespace stacking_core::simulation_detail
