#pragma once

#include <stacking_core/types.hpp>

#include <Eigen/Core>

#include <vector>

namespace stacking_core {

struct contact_force_config_t {
  int max_iters = 1000;
  Scalar tol_abs = 1e-4;
  Scalar tol_rel = 1e-5;
  // Graph ADMM penalties and their balancing interval.
  Scalar beta_consensus = 1.0;
  Scalar beta_contact = 1.0;
  int beta_update_interval = 20;
};

struct contact_force_stats_t {
  int iters = 0;
  bool converged = true;
  Scalar primal_residual = 0.0;
  Scalar dual_residual = 0.0;
};

// One local [tangent_1, tangent_2, normal] force per contact. The Hessian
// must be positive definite; friction is a positive coefficient per contact.
struct contact_cone_qp_t {
  Eigen::MatrixXd hessian;
  Eigen::VectorXd linear;
  std::vector<Scalar> friction;
  Scalar eps = 1e-8;
};

[[nodiscard]] contact_force_stats_t solve_contact_cone_qp(
  contact_cone_qp_t const& problem,
  Eigen::VectorXd& forces,
  contact_force_config_t const& config);

[[nodiscard]] contact_force_stats_t solve_contact_cone_alm(
  contact_cone_qp_t const& problem,
  Eigen::VectorXd& forces,
  Eigen::VectorXd& multipliers,
  contact_force_config_t const& config);

} // namespace stacking_core
