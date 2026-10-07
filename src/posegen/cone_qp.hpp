#pragma once

#include <stacking_core/contact_force/cone_qp.hpp>
#include <stacking_core/posegen/types.hpp>

namespace stacking_core::posegen_detail {

using cone_qp_problem_t = contact_cone_qp_t;

inline contact_force_config_t force_config(
  posegen_force_solver_config_t const& config) {
  return contact_force_config_t {
    .max_iters = config.max_iters,
    .tol_abs = config.tol_abs,
    .tol_rel = config.tol_rel,
    .beta_consensus = config.beta_consensus,
    .beta_contact = config.beta_contact,
    .beta_update_interval = config.beta_update_interval,
  };
}

inline posegen_force_solver_stats_t force_stats(contact_force_stats_t stats) {
  return posegen_force_solver_stats_t {
    .iters = stats.iters,
    .converged = stats.converged,
    .primal_residual = stats.primal_residual,
    .dual_residual = stats.dual_residual,
  };
}

inline posegen_force_solver_stats_t solve_cone_qp(
  cone_qp_problem_t const& problem, Eigen::VectorXd& forces,
  posegen_force_solver_config_t const& config) {
  return force_stats(solve_contact_cone_qp(problem, forces,
                                           force_config(config)));
}

inline posegen_force_solver_stats_t solve_cone_alm(
  cone_qp_problem_t const& problem, Eigen::VectorXd& forces,
  Eigen::VectorXd& multipliers,
  posegen_force_solver_config_t const& config) {
  return force_stats(solve_contact_cone_alm(problem, forces, multipliers,
                                            force_config(config)));
}

} // namespace stacking_core::posegen_detail
