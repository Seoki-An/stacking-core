#pragma once

#include "evaluation.hpp"

#include <stacking_core/collision.hpp>

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace stacking_core::grasp_detail {

  struct force_contact_t {
    diffable_contact_feature_t feature;
    matrix67_t body_jac = matrix67_t::Zero();
    std::size_t contact_index = 0;
  };

  struct force_evaluation_t {
    Scalar cost = 0.0;
    Eigen::VectorXd grad;
    Eigen::MatrixXd hess;

    [[nodiscard]] bool finite() const noexcept;
  };

  struct force_refinement_t {
    Scalar cost = 0.0;
    vector7_t grad = vector7_t::Zero();
    std::vector<Vector3> contact_forces;
    // Newton or ADMM iterations, and Newton's evaluate_contact_forces calls,
    // over all wrenches.
    std::size_t iters = 0;
    std::size_t evaluations = 0;

    [[nodiscard]] bool finite() const noexcept;
  };

  // Force-space disturbances whose resistance the refinement scores.
  [[nodiscard]] std::array<Vector6, 5> disturbance_wrenches(Scalar scale);

  // [tangent, normal x tangent, normal]: the frame of contact-frame forces.
  [[nodiscard]] Matrix3 contact_frame(Vector3 const& normal);

  // Maps the body wrench about center to contact-frame coordinates. Its
  // transpose maps a contact-frame force at point to that wrench.
  [[nodiscard]] Matrix36 contact_jacobian(
    Vector3 const& point, Vector3 const& normal, Vector3 const& center);

  // Largest change of the ADMM penalty in one residual-balancing update. FP32
  // needs the bound, because beta * aux - dual cancels when beta is large;
  // the FP64 solver applies it too, so both run the same iteration.
  inline constexpr Scalar admm_beta_factor_max = 10.0;

  struct admm_forces_t {
    // Projected, cone-feasible forces in contact frames.
    std::vector<Vector3> forces;
    int iters = 0;
    bool converged = false;
  };

  // The cone_admm subproblem for one wrench: contact i has the Jacobian
  // jacobians[i] and the force regularization diags[i] = rho + k_comp gap^2.
  [[nodiscard]] admm_forces_t solve_admm_forces(
    std::span<Matrix36 const> jacobians, std::span<Scalar const> diags,
    Vector6 const& wrench, grasp_force_config_t const& config);

  [[nodiscard]] force_evaluation_t evaluate_contact_forces(
    Eigen::Ref<Eigen::VectorXd const> forces,
    std::vector<force_contact_t> const& contacts, Vector6 const& wrench,
    Vector3 const& center, grasp_force_config_t const& config);

  [[nodiscard]] force_refinement_t refine_contact_forces(
    std::vector<force_contact_t> const& contacts, Vector3 const& center,
    grasp_force_config_t const& config);

}  // namespace stacking_core::grasp_detail
