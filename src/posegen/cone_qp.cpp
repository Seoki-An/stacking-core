#include "cone_qp.hpp"

#include <stacking_core/optimization/truncated_conjugate_gradient.hpp>

#include <Eigen/Cholesky>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace stacking_core::posegen_detail {

namespace {

// Fraction of the distance to the cone boundary a step is allowed to take.
constexpr Scalar boundary_fraction = 0.995;

// Constraint value of one contact: negative strictly inside the cone.
Scalar constraint(
  Eigen::VectorXd const& f, std::size_t e, Scalar friction, Scalar eps) {
  auto const block = f.segment<3>(static_cast<Eigen::Index>(3 * e));
  return std::sqrt(
    block[0] * block[0] + block[1] * block[1] + eps * eps) -
    friction * block[2];
}

bool interior(cone_qp_problem_t const& problem, Eigen::VectorXd const& f) {
  for (std::size_t e = 0; e < problem.friction.size(); ++e) {
    if (!(constraint(f, e, problem.friction[e], problem.eps) < 0.0)) {
      return false;
    }
  }
  return true;
}

// Purely normal forces sit strictly inside every cone regardless of friction.
Eigen::VectorXd interior_start(cone_qp_problem_t const& problem) {
  Eigen::VectorXd f = Eigen::VectorXd::Zero(
    static_cast<Eigen::Index>(3 * problem.friction.size()));
  for (std::size_t e = 0; e < problem.friction.size(); ++e) {
    Scalar const friction = std::max(problem.friction[e], Scalar {1e-12});
    f[static_cast<Eigen::Index>(3 * e) + 2] =
      std::max(Scalar {1.0}, 4.0 * problem.eps / friction);
  }
  return f;
}

Vector3 constraint_grad(
  Eigen::VectorXd const& f, std::size_t e, Scalar friction, Scalar eps) {
  auto const block = f.segment<3>(static_cast<Eigen::Index>(3 * e));
  Scalar const r =
    std::sqrt(block[0] * block[0] + block[1] * block[1] + eps * eps);
  return Vector3 {block[0] / r, block[1] / r, -friction};
}

// Hessian of the constraint. Only the tangential block is non-zero, and it is
// positive semi-definite, so the condensed Newton matrix stays definite.
Matrix3 constraint_hess(
  Eigen::VectorXd const& f, std::size_t e, Scalar eps) {
  auto const block = f.segment<3>(static_cast<Eigen::Index>(3 * e));
  Scalar const r =
    std::sqrt(block[0] * block[0] + block[1] * block[1] + eps * eps);
  Matrix3 out = Matrix3::Zero();
  out(0, 0) = (1.0 - block[0] * block[0] / (r * r)) / r;
  out(1, 1) = (1.0 - block[1] * block[1] / (r * r)) / r;
  out(0, 1) = -block[0] * block[1] / (r * r * r);
  out(1, 0) = out(0, 1);
  return out;
}

// The problem Hessian plus one extra 3x3 block per contact on the diagonal.
// Two contacts couple only when they share a body, so the matrix inherits the
// Hessian's sparsity. The pattern never changes within a solve, so the matrix
// is built once and only the diagonal blocks are then written in place.
struct newton_matrix_t {
  Eigen::SparseMatrix<Scalar> matrix;
  std::vector<Matrix3> hessian_diagonal;
  std::vector<Eigen::Index> diagonal_index;

  explicit newton_matrix_t(cone_qp_problem_t const& problem) {
    std::size_t const count = problem.friction.size();
    Eigen::Index const dim = static_cast<Eigen::Index>(3 * count);
    std::vector<Eigen::Triplet<Scalar>> triplets;
    for (Eigen::Index col = 0; col < dim; ++col) {
      for (Eigen::Index row = 0; row < dim; ++row) {
        if (problem.hessian(row, col) != 0.0) {
          triplets.emplace_back(row, col, problem.hessian(row, col));
        }
      }
    }
    for (std::size_t e = 0; e < count; ++e) {
      Eigen::Index const base_index = static_cast<Eigen::Index>(3 * e);
      for (Eigen::Index j = 0; j < 3; ++j) {
        for (Eigen::Index i = 0; i < 3; ++i) {
          triplets.emplace_back(base_index + i, base_index + j, 0.0);
        }
      }
    }
    matrix.resize(dim, dim);
    matrix.setFromTriplets(triplets.begin(), triplets.end());
    matrix.makeCompressed();

    hessian_diagonal.resize(count);
    diagonal_index.assign(9 * count, -1);
    for (std::size_t e = 0; e < count; ++e) {
      Eigen::Index const base_index = static_cast<Eigen::Index>(3 * e);
      hessian_diagonal[e] =
        problem.hessian.block<3, 3>(base_index, base_index);
      for (Eigen::Index j = 0; j < 3; ++j) {
        for (Eigen::Index i = 0; i < 3; ++i) {
          for (Eigen::Index k = matrix.outerIndexPtr()[base_index + j];
               k < matrix.outerIndexPtr()[base_index + j + 1]; ++k) {
            if (matrix.innerIndexPtr()[k] == base_index + i) {
              diagonal_index[9 * e + 3 * j + i] = k;
              break;
            }
          }
        }
      }
    }
  }

  // Sets contact e's diagonal block to its Hessian block plus `block`.
  void set_block(std::size_t e, Matrix3 const& block) {
    Matrix3 const value = hessian_diagonal[e] + block;
    for (Eigen::Index j = 0; j < 3; ++j) {
      for (Eigen::Index i = 0; i < 3; ++i) {
        matrix.valuePtr()[diagonal_index[9 * e + 3 * j + i]] = value(i, j);
      }
    }
  }
};

// The Newton matrix in coordinates scaled by its per-contact diagonal blocks,
// y = L' s with L_e L_e' = B_ee. A trust region in y bounds each contact's
// step in the norm of its own curvature, so the stiff tangential directions
// of a nearly sticking contact no longer cap the step along the soft normal
// direction. It presents the product and finiteness check that
// truncated_conjugate_gradient() needs.
struct scaled_operator_t {
  Eigen::SparseMatrix<Scalar> const& matrix;
  std::vector<Eigen::LLT<Matrix3>> const& scaling;

  [[nodiscard]] bool allFinite() const {
    return Eigen::Map<Eigen::VectorXd const>(
      matrix.valuePtr(), matrix.nonZeros()).allFinite();
  }

  // s = L^-T y
  [[nodiscard]] Eigen::VectorXd unscale(Eigen::VectorXd const& y) const {
    Eigen::VectorXd s(y.size());
    for (std::size_t e = 0; e < scaling.size(); ++e) {
      Eigen::Index const row = static_cast<Eigen::Index>(3 * e);
      s.segment<3>(row) =
        scaling[e].matrixU().solve(Vector3 {y.segment<3>(row)});
    }
    return s;
  }

  // L^-1 v
  [[nodiscard]] Eigen::VectorXd scale(Eigen::VectorXd const& v) const {
    Eigen::VectorXd y(v.size());
    for (std::size_t e = 0; e < scaling.size(); ++e) {
      Eigen::Index const row = static_cast<Eigen::Index>(3 * e);
      y.segment<3>(row) =
        scaling[e].matrixL().solve(Vector3 {v.segment<3>(row)});
    }
    return y;
  }

  [[nodiscard]] Eigen::VectorXd operator*(Eigen::VectorXd const& y) const {
    return scale(matrix * unscale(y));
  }
};

}  // namespace

posegen_force_solver_stats_t solve_cone_qp(
  cone_qp_problem_t const& problem,
  Eigen::VectorXd& forces,
  posegen_force_solver_config_t const& config) {
  std::size_t const count = problem.friction.size();
  Eigen::Index const dim = static_cast<Eigen::Index>(3 * count);
  posegen_force_solver_stats_t stats;
  if (count == 0) {
    forces.resize(0);
    stats.converged = true;
    return stats;
  }
  if (forces.size() != dim || !interior(problem, forces)) {
    forces = interior_start(problem);
  }

  Eigen::VectorXd multiplier = Eigen::VectorXd::Ones(
    static_cast<Eigen::Index>(count));
  Eigen::VectorXd slack(static_cast<Eigen::Index>(count));
  // Each constraint touches only its own contact, so the constraint Jacobian
  // is stored as one 3-vector per contact rather than a mostly empty matrix.
  // Every product it appears in is then linear in the number of contacts.
  std::vector<Vector3> gradient(count, Vector3::Zero());
  Eigen::VectorXd residual(dim);

  newton_matrix_t newton(problem);
  Eigen::SimplicialLLT<Eigen::SparseMatrix<Scalar>> llt;
  llt.analyzePattern(newton.matrix);

  auto refresh = [&]() {
    residual = problem.hessian * forces + problem.linear;
    for (std::size_t e = 0; e < count; ++e) {
      Eigen::Index const row = static_cast<Eigen::Index>(e);
      slack[row] = -constraint(forces, e, problem.friction[e], problem.eps);
      gradient[e] =
        constraint_grad(forces, e, problem.friction[e], problem.eps);
      residual.segment<3>(static_cast<Eigen::Index>(3 * e)) +=
        multiplier[row] * gradient[e];
    }
  };

  // Largest step that keeps every cone and every multiplier strictly positive.
  auto max_step = [&](Eigen::VectorXd const& d_force,
                      Eigen::VectorXd const& d_multiplier) {
    Scalar alpha = 1.0;
    for (Eigen::Index i = 0; i < multiplier.size(); ++i) {
      if (d_multiplier[i] < 0.0) {
        alpha = std::min(
          alpha, -boundary_fraction * multiplier[i] / d_multiplier[i]);
      }
    }
    for (int trial = 0; trial < 64; ++trial) {
      Eigen::VectorXd const candidate = forces + alpha * d_force;
      bool ok = true;
      for (std::size_t e = 0; e < count && ok; ++e) {
        Scalar const value = -constraint(
          candidate, e, problem.friction[e], problem.eps);
        ok = value > (1.0 - boundary_fraction) *
          slack[static_cast<Eigen::Index>(e)];
      }
      if (ok) {
        return alpha;
      }
      alpha *= 0.5;
    }
    return Scalar {0.0};
  };

  refresh();
  for (int iter = 0; iter < config.max_iters; ++iter) {
    stats.iters = iter + 1;
    Scalar const gap = multiplier.dot(slack) / static_cast<Scalar>(count);
    Scalar const dual_norm = residual.cwiseAbs().maxCoeff();
    Scalar const scale = std::max(
      Scalar {1.0}, (problem.hessian * forces).cwiseAbs().maxCoeff());
    stats.primal_residual = gap;
    stats.dual_residual = dual_norm;
    if (gap < config.tol_abs &&
        dual_norm < config.tol_abs + config.tol_rel * scale) {
      stats.converged = true;
      break;
    }

    // Condensed Newton matrix, shared by the predictor and the corrector.
    for (std::size_t e = 0; e < count; ++e) {
      Eigen::Index const row = static_cast<Eigen::Index>(e);
      newton.set_block(
        e,
        multiplier[row] * constraint_hess(forces, e, problem.eps) +
          (multiplier[row] / slack[row]) * gradient[e] *
            gradient[e].transpose());
    }

    llt.factorize(newton.matrix);
    if (llt.info() != Eigen::Success) {
      return stats;
    }
    Eigen::VectorXd const base =
      -(problem.hessian * forces + problem.linear);

    auto direction = [&](Scalar barrier) {
      Eigen::VectorXd rhs = base;
      if (barrier > 0.0) {
        for (std::size_t e = 0; e < count; ++e) {
          rhs.segment<3>(static_cast<Eigen::Index>(3 * e)) -=
            (barrier / slack[static_cast<Eigen::Index>(e)]) * gradient[e];
        }
      }
      Eigen::VectorXd const d_force = llt.solve(rhs);
      Eigen::VectorXd d_slack(static_cast<Eigen::Index>(count));
      for (std::size_t e = 0; e < count; ++e) {
        d_slack[static_cast<Eigen::Index>(e)] = -gradient[e].dot(
          d_force.segment<3>(static_cast<Eigen::Index>(3 * e)));
      }
      Eigen::VectorXd const d_multiplier =
        ((barrier - (multiplier.array() * slack.array()) -
          multiplier.array() * d_slack.array()) /
         slack.array())
          .matrix();
      return std::pair {d_force, d_multiplier};
    };

    // Predictor: how much progress a pure Newton step would make.
    auto const [affine_force, affine_multiplier] = direction(0.0);
    Scalar const affine_alpha = max_step(affine_force, affine_multiplier);
    Eigen::VectorXd affine_slack(static_cast<Eigen::Index>(count));
    for (std::size_t e = 0; e < count; ++e) {
      affine_slack[static_cast<Eigen::Index>(e)] = -constraint(
        (forces + affine_alpha * affine_force).eval(), e,
        problem.friction[e], problem.eps);
    }
    Scalar const affine_gap =
      (multiplier + affine_alpha * affine_multiplier).dot(affine_slack) /
      static_cast<Scalar>(count);

    // Mehrotra's centering rule: take a short step when the predictor was
    // unproductive, and a nearly pure Newton step when it was good.
    Scalar const sigma = gap > 0.0
      ? std::clamp(
          std::pow(affine_gap / gap, 3.0), Scalar {1e-8}, Scalar {1.0})
      : Scalar {1e-8};
    auto const [d_force, d_multiplier] = direction(sigma * gap);

    Scalar const alpha = max_step(d_force, d_multiplier);
    if (alpha <= 0.0) {
      return stats;
    }
    forces += alpha * d_force;
    multiplier += alpha * d_multiplier;
    multiplier = multiplier.cwiseMax(Scalar {1e-14});
    refresh();
  }
  return stats;
}

posegen_force_solver_stats_t solve_cone_alm(
  cone_qp_problem_t const& problem,
  Eigen::VectorXd& forces,
  Eigen::VectorXd& multipliers,
  posegen_force_solver_config_t const& config) {
  // The penalty grows whenever an outer iteration fails to shrink the primal
  // residual by `feasibility_decrease`.
  constexpr Scalar penalty_init = 10.0;
  constexpr Scalar penalty_growth = 10.0;
  constexpr Scalar penalty_max = 1e8;
  constexpr Scalar feasibility_decrease = 0.25;
  // Trust-region rules, as in the pose optimization.
  constexpr Scalar radius_init = 1.0;
  constexpr Scalar radius_reduction_rate = 0.25;
  constexpr Scalar radius_expansion_rate = 2.0;
  constexpr Scalar radius_lower_thresh = 0.25;
  constexpr Scalar radius_upper_thresh = 0.75;
  constexpr Scalar improvement_thresh = 0.125;
  constexpr Scalar cg_tol = 0.1;

  std::size_t const count = problem.friction.size();
  Eigen::Index const dim = static_cast<Eigen::Index>(3 * count);
  posegen_force_solver_stats_t stats;
  if (count == 0) {
    forces.resize(0);
    multipliers.resize(0);
    stats.converged = true;
    return stats;
  }
  if (forces.size() != dim) {
    forces = Eigen::VectorXd::Zero(dim);
  }
  if (multipliers.size() != static_cast<Eigen::Index>(count)) {
    multipliers = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(count));
  }
  stats.converged = false;

  Eigen::SparseMatrix<Scalar> const hessian = problem.hessian.sparseView();
  newton_matrix_t newton(problem);
  std::vector<Eigen::LLT<Matrix3>> scaling(count);
  Scalar penalty = penalty_init;

  // Value and gradient of the augmented Lagrangian for the current
  // multipliers and penalty.
  auto merit = [&](Eigen::VectorXd const& f, Eigen::VectorXd& grad) {
    grad = hessian * f;
    Scalar value = 0.5 * f.dot(grad) + problem.linear.dot(f);
    grad += problem.linear;
    for (std::size_t e = 0; e < count; ++e) {
      Scalar const lambda = multipliers[static_cast<Eigen::Index>(e)];
      Scalar const active = std::max(
        Scalar {0.0},
        lambda + penalty * constraint(f, e, problem.friction[e], problem.eps));
      value += (active * active - lambda * lambda) / (2.0 * penalty);
      if (active > 0.0) {
        grad.segment<3>(static_cast<Eigen::Index>(3 * e)) += active *
          constraint_grad(f, e, problem.friction[e], problem.eps);
      }
    }
    return value;
  };

  auto dual_tol = [&]() {
    return config.tol_abs + config.tol_rel * std::max(
      Scalar {1.0}, (hessian * forces).cwiseAbs().maxCoeff());
  };

  Scalar radius = radius_init;
  Scalar prev_primal = std::numeric_limits<Scalar>::infinity();
  Eigen::VectorXd grad;
  Eigen::VectorXd next_grad;
  Scalar value = merit(forces, grad);
  for (int outer = 0; outer < config.max_iters; ++outer) {
    while (stats.iters < config.max_iters &&
           grad.cwiseAbs().maxCoeff() >= dual_tol()) {
      ++stats.iters;
      // Generalized Hessian: an inactive contact contributes nothing, and an
      // active one a positive semi-definite block, so the matrix stays at
      // least as definite as the problem Hessian and every diagonal block
      // has a Cholesky factor.
      for (std::size_t e = 0; e < count; ++e) {
        Scalar const active = multipliers[static_cast<Eigen::Index>(e)] +
          penalty * constraint(forces, e, problem.friction[e], problem.eps);
        Matrix3 block = Matrix3::Zero();
        if (active > 0.0) {
          Vector3 const c_grad =
            constraint_grad(forces, e, problem.friction[e], problem.eps);
          block = penalty * c_grad * c_grad.transpose() +
            active * constraint_hess(forces, e, problem.eps);
        }
        newton.set_block(e, block);
        scaling[e].compute(newton.hessian_diagonal[e] + block);
      }
      scaled_operator_t const op {newton.matrix, scaling};
      auto const [scaled_step, boundary] = truncated_conjugate_gradient(
        op.scale(-grad), op, cg_tol, radius);
      Eigen::VectorXd const step = op.unscale(scaled_step);
      Scalar const predicted =
        -(grad.dot(step) + 0.5 * step.dot(newton.matrix * step));
      Eigen::VectorXd const next = forces + step;
      Scalar const next_value = merit(next, next_grad);
      // Near the solution the predicted reduction falls below the rounding
      // error of the merit itself, and the model is trusted instead.
      Scalar const noise = 10.0 * std::numeric_limits<Scalar>::epsilon() *
        std::max(Scalar {1.0}, std::abs(value));
      Scalar const ratio =
        predicted <= noise ? 1.0 : (value - next_value) / predicted;
      if (ratio > improvement_thresh) {
        forces = next;
        value = next_value;
        grad.swap(next_grad);
      }
      if (!(ratio >= radius_lower_thresh)) {
        radius *= radius_reduction_rate;
      } else if (ratio > radius_upper_thresh && boundary) {
        radius *= radius_expansion_rate;
      }
    }

    // Updating the multipliers makes the merit gradient at `forces` exactly
    // the stationarity residual of the Lagrangian.
    Scalar primal = 0.0;
    for (std::size_t e = 0; e < count; ++e) {
      Eigen::Index const row = static_cast<Eigen::Index>(e);
      Scalar const c =
        constraint(forces, e, problem.friction[e], problem.eps);
      primal = std::max(
        primal, std::abs(std::max(c, -multipliers[row] / penalty)));
      multipliers[row] = std::max(Scalar {0.0}, multipliers[row] + penalty * c);
    }
    stats.primal_residual = primal;
    stats.dual_residual = grad.cwiseAbs().maxCoeff();
    if (primal < config.tol_abs && stats.dual_residual < dual_tol()) {
      stats.converged = true;
      break;
    }
    if (stats.iters == config.max_iters) {
      break;
    }
    if (primal > feasibility_decrease * prev_primal) {
      penalty = std::min(penalty_growth * penalty, penalty_max);
    }
    prev_primal = primal;
    value = merit(forces, grad);
  }
  return stats;
}

}  // namespace stacking_core::posegen_detail
