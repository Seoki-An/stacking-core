#include "force.hpp"

#include <Eigen/Cholesky>
#include <Eigen/LU>

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

namespace stacking_core::grasp_detail {
  namespace {

    // Projection onto |f[0:3]| <= friction f[3], the lifted smoothed cone.
    Vector4 project_lifted_cone(Vector4 const& f, Scalar friction) {
      Scalar const r = f.head<3>().norm();
      Scalar const n = f[3];
      if (n < -friction * r) {
        return Vector4::Zero();
      }
      if (r < friction * n) {
        return f;
      }
      Scalar const projected = (friction * r + n) / (friction * friction + 1.0);
      Vector4 out;
      out << friction * projected * f.head<3>() / r, projected;
      return out;
    }

    Vector3 reduce_lifted(Vector4 const& f) {
      return Vector3 {f[0], f[1], f[3]};
    }

    struct cone_projection_t {
      Vector3 force = Vector3::Zero();
      Matrix3 d_force_d_normal = Matrix3::Zero();
      Matrix3 d_force_d_force = Matrix3::Zero();
    };

    cone_projection_t project_friction_cone(
      Vector3 const& force, Vector3 const& normal, Scalar friction) {
      cone_projection_t out;
      Scalar const norm = force.norm();
      if (norm < 1e-6) {
        return out;
      }

      Scalar const cosine = std::clamp(normal.dot(force / norm), -1.0, 1.0);
      Scalar const angle = std::acos(cosine);
      Scalar const cone_angle = std::atan(friction);
      if (angle >= cone_angle + std::numbers::pi_v<Scalar> / 2.0) {
        return out;
      }
      if (angle <= cone_angle) {
        out.force = force;
        out.d_force_d_force = Matrix3::Identity();
        return out;
      }

      Vector3 const tangent = force - force.dot(normal) * normal;
      Vector3 const u = tangent.normalized();
      Vector3 const v = normal + friction * u;
      Vector3 const w = v.normalized();
      out.force = force.dot(w) * w;

      Matrix3 const d_force_d_w =
        w * force.transpose() + force.dot(w) * Matrix3::Identity();
      Matrix3 const d_w_d_v =
        (Matrix3::Identity() - w * w.transpose()) / v.norm();
      Matrix3 const d_v_d_u = friction * Matrix3::Identity();
      Matrix3 const d_u_d_tangent =
        (Matrix3::Identity() - u * u.transpose()) / tangent.norm();
      Matrix3 const d_tangent_d_normal =
        -force.dot(normal) * Matrix3::Identity() - normal * force.transpose();
      Matrix3 const d_v_d_normal =
        Matrix3::Identity() + d_v_d_u * d_u_d_tangent * d_tangent_d_normal;
      Matrix3 const d_tangent_d_force =
        Matrix3::Identity() - normal * normal.transpose();

      out.d_force_d_normal = d_force_d_w * d_w_d_v * d_v_d_normal;
      out.d_force_d_force = w * w.transpose() +
        d_force_d_w * d_w_d_v * d_v_d_u * d_u_d_tangent * d_tangent_d_force;
      return out;
    }

    Eigen::Matrix<Scalar, 6, 3> wrench_map(
      Vector3 const& point, Vector3 const& center) {
      Eigen::Matrix<Scalar, 6, 3> G;
      G.topRows<3>() = Matrix3::Identity();
      G.bottomRows<3>() = skew(point - center);
      return G;
    }

  }  // namespace

  std::array<Vector6, 5> disturbance_wrenches(Scalar scale) {
    std::array<Vector6, 5> out;
    out[0] << 0.0, 0.0, -10.0, 0.0, 0.0, 0.0;
    out[1] << 1.0, 0.0, 0.0, 0.0, 0.0, 0.0;
    out[2] << -1.0, 0.0, 0.0, 0.0, 0.0, 0.0;
    out[3] << 0.0, 1.0, 0.0, 0.0, 0.0, 0.0;
    out[4] << 0.0, -1.0, 0.0, 0.0, 0.0, 0.0;
    for (Vector6& wrench : out) {
      wrench *= scale;
    }
    return out;
  }

  bool force_evaluation_t::finite() const noexcept {
    return std::isfinite(cost) && grad.allFinite() && hess.allFinite();
  }

  bool force_refinement_t::finite() const noexcept {
    if (!std::isfinite(cost) || !grad.allFinite()) {
      return false;
    }
    return std::all_of(
      contact_forces.begin(), contact_forces.end(),
      [](Vector3 const& force) { return force.allFinite(); });
  }

  namespace {

    // Terms that stay fixed while one refinement varies the forces: the
    // contact wrench maps, the wrench weight, and the wrench Hessian blocks.
    struct force_model_t {
      std::vector<Eigen::Matrix<Scalar, 6, 3>> maps;
      Matrix6 W = Matrix6::Identity();
      Eigen::MatrixXd wrench_hess;
    };

    force_model_t make_force_model(
      std::vector<force_contact_t> const& contacts, Vector3 const& center,
      grasp_force_config_t const& config) {
      Eigen::Index const count = static_cast<Eigen::Index>(contacts.size());
      force_model_t model;
      model.W.bottomRightCorner<3, 3>() *= config.weight.moment;
      model.maps.reserve(contacts.size());
      for (force_contact_t const& contact : contacts) {
        model.maps.push_back(wrench_map(contact.feature.point_second, center));
      }
      model.wrench_hess = Eigen::MatrixXd::Zero(3 * count, 3 * count);
      for (Eigen::Index i = 0; i < count; ++i) {
        auto const& G_i = model.maps[static_cast<std::size_t>(i)];
        for (Eigen::Index j = 0; j < count; ++j) {
          auto const& G_j = model.maps[static_cast<std::size_t>(j)];
          model.wrench_hess.block<3, 3>(3 * i, 3 * j) +=
            config.weight.wrench * G_i.transpose() * model.W * G_j;
        }
      }
      return model;
    }

    // Writes into out without reallocating it. The Hessian is skipped when
    // with_hess is false; bracketing trials only read the gradient.
    void evaluate_forces(
      force_model_t const& model, Eigen::Ref<Eigen::VectorXd const> forces,
      std::vector<force_contact_t> const& contacts, Vector6 const& wrench,
      grasp_force_config_t const& config, bool with_hess,
      force_evaluation_t& out) {
      Eigen::Index const count = static_cast<Eigen::Index>(contacts.size());
      out.cost = 0.0;
      out.grad.setZero(3 * count);
      if (with_hess) {
        out.hess = model.wrench_hess;
      }

      Vector6 total = Vector6::Zero();
      for (Eigen::Index i = 0; i < count; ++i) {
        total += model.maps[static_cast<std::size_t>(i)] *
          forces.segment<3>(3 * i);
      }
      Vector6 const residual = wrench + total;
      out.cost += config.weight.wrench * 0.5 * residual.dot(model.W * residual);
      for (Eigen::Index i = 0; i < count; ++i) {
        auto const& G_i = model.maps[static_cast<std::size_t>(i)];
        out.grad.segment<3>(3 * i) +=
          config.weight.wrench * G_i.transpose() * model.W * residual;
      }

      for (Eigen::Index i = 0; i < count; ++i) {
        force_contact_t const& contact = contacts[static_cast<std::size_t>(i)];
        Vector3 const force = forces.segment<3>(3 * i);
        Scalar const gap = contact.feature.gap;
        out.cost +=
          config.weight.complementarity * 0.5 * gap * gap * force.squaredNorm();
        out.grad.segment<3>(3 * i) +=
          config.weight.complementarity * gap * gap * force;
        if (with_hess) {
          out.hess.block<3, 3>(3 * i, 3 * i) +=
            config.weight.complementarity * gap * gap * Matrix3::Identity();
        }

        cone_projection_t const projection =
          project_friction_cone(force, contact.feature.normal, config.friction);
        Vector3 const cone_residual = force - projection.force;
        out.cost += config.weight.cone * 0.5 * cone_residual.squaredNorm();
        out.grad.segment<3>(3 * i) += config.weight.cone * cone_residual;
        if (with_hess) {
          out.hess.block<3, 3>(3 * i, 3 * i) += config.weight.cone *
            (Matrix3::Identity() - projection.d_force_d_force);
        }
      }
    }

  }  // namespace

  force_evaluation_t evaluate_contact_forces(
    Eigen::Ref<Eigen::VectorXd const> forces,
    std::vector<force_contact_t> const& contacts, Vector6 const& wrench,
    Vector3 const& center, grasp_force_config_t const& config) {
    force_evaluation_t out;
    evaluate_forces(
      make_force_model(contacts, center, config), forces, contacts, wrench,
      config, true, out);
    return out;
  }

  Matrix3 contact_frame(Vector3 const& normal) {
    Vector3 const tangent = normal.unitOrthogonal();
    Matrix3 R;
    R << tangent, normal.cross(tangent), normal;
    return R;
  }

  Matrix36 contact_jacobian(
    Vector3 const& point, Vector3 const& normal, Vector3 const& center) {
    Matrix36 G_t;
    G_t << Matrix3::Identity(), skew(point - center).transpose();
    return contact_frame(normal).transpose() * G_t;
  }

  // ADMM on f = z, z in the lifted cone: a Woodbury solve of the quadratic
  // force update, a projection per contact, and a dual update. Every
  // admm.beta_update_interval iterations beta is rebalanced between the
  // primal and dual residuals, by at most admm_beta_factor_max.
  admm_forces_t solve_admm_forces(
    std::span<Matrix36 const> jacobians, std::span<Scalar const> diags,
    Vector6 const& wrench, grasp_force_config_t const& config) {
    std::size_t const count = jacobians.size();
    contact_force_config_t const& admm = config.admm;
    Vector6 weight = Vector6::Constant(config.weight.wrench);
    weight.tail<3>() *= config.weight.moment;

    std::vector<Vector3> q(count);
    std::vector<Vector3> rhs(count);
    std::vector<Vector3> force(count);
    std::vector<Vector3> previous(count, Vector3::Zero());
    std::vector<Vector4> aux(count, Vector4::Zero());
    std::vector<Vector4> dual(count, Vector4::Zero());
    std::vector<Scalar> d_inv(count);
    for (std::size_t i = 0; i < count; ++i) {
      q[i] = jacobians[i] * weight.cwiseProduct(wrench);
    }

    admm_forces_t out;
    Scalar beta = admm.beta_contact;
    Eigen::PartialPivLU<Matrix6> capacitance;
    bool dirty = true;
    for (int iter = 0; iter < admm.max_iters; ++iter) {
      if (dirty) {
        Matrix6 S = Matrix6::Identity();
        for (std::size_t i = 0; i < count; ++i) {
          d_inv[i] = 1.0 / (diags[i] + beta);
          S.noalias() += weight.asDiagonal() *
            (d_inv[i] * jacobians[i].transpose() * jacobians[i]);
        }
        capacitance.compute(S);
      }
      Vector6 y = Vector6::Zero();
      for (std::size_t i = 0; i < count; ++i) {
        rhs[i] = beta * reduce_lifted(aux[i]) - reduce_lifted(dual[i]) - q[i];
        y += jacobians[i].transpose() * (d_inv[i] * rhs[i]);
      }
      Vector6 const proj = capacitance.solve(weight.cwiseProduct(y));

      Scalar primal_res = 0.0;
      Scalar primal_scale = 1e-3;
      Scalar dual_sq = 0.0;
      Scalar dual_scale = 1e-3;
      for (std::size_t i = 0; i < count; ++i) {
        force[i] = d_inv[i] * (rhs[i] - jacobians[i] * proj);
        Vector3 const residual = rhs[i] - beta * force[i];
        dual_scale = std::max(
          {dual_scale, residual.cwiseAbs().maxCoeff(),
           q[i].cwiseAbs().maxCoeff()});
        dual_sq += (residual + q[i] + reduce_lifted(dual[i])).squaredNorm();

        Vector4 const expanded {force[i][0], force[i][1], config.eps, force[i][2]};
        aux[i] = project_lifted_cone(expanded + dual[i] / beta, config.friction);
        Vector4 const gap = expanded - aux[i];
        dual[i] += beta * gap;
        // Like solve_contact_graph_admm, the primal residual also counts the
        // change of the force.
        primal_res += gap.norm() + (force[i] - previous[i]).norm();
        previous[i] = force[i];
        primal_scale = std::max(
          {primal_scale, force[i].cwiseAbs().maxCoeff(),
           aux[i].cwiseAbs().maxCoeff()});
        dual_scale = std::max(dual_scale, dual[i].cwiseAbs().maxCoeff());
      }
      Scalar const dual_res = std::sqrt(dual_sq);

      dirty = false;
      if ((iter + 1) % admm.beta_update_interval == 0) {
        Scalar const dual_ratio = dual_res / dual_scale;
        Scalar const ratio = dual_ratio > 0.0
          ? std::sqrt((primal_res / primal_scale) / dual_ratio)
          : 1.0;
        if (std::isfinite(ratio) && ratio > 0.0) {
          beta *= std::clamp(
            ratio, 1.0 / admm_beta_factor_max, admm_beta_factor_max);
          dirty = true;
        }
      }
      out.iters = iter + 1;
      if (
        primal_res < admm.tol_abs + admm.tol_rel * primal_scale &&
        dual_res < admm.tol_abs + admm.tol_rel * dual_scale) {
        out.converged = true;
        break;
      }
    }
    out.forces.reserve(count);
    for (Vector4 const& value : aux) {
      out.forces.push_back(reduce_lifted(value));
    }
    return out;
  }

  namespace {

    // The cone_admm value and its envelope gradient. In contact coordinates
    // the cone does not depend on the grasp, so the gradient differentiates
    // the objective at the fixed optimum. A world force F = R f follows its
    // normal by the smallest rotation, dF = [(F.n) I - n F'] dn; rotations
    // about the normal leave the optimal value unchanged.
    force_refinement_t refine_admm(
      std::vector<force_contact_t> const& contacts, Vector3 const& center,
      grasp_force_config_t const& config) {
      force_refinement_t out;
      std::size_t const count = contacts.size();
      Vector6 weight = Vector6::Constant(config.weight.wrench);
      weight.tail<3>() *= config.weight.moment;
      std::vector<Matrix36> jacobians;
      std::vector<Scalar> diags;
      std::vector<Matrix3> frames;
      for (force_contact_t const& contact : contacts) {
        Vector3 const& point = contact.feature.point_second;
        Vector3 const& normal = contact.feature.normal;
        frames.push_back(contact_frame(normal));
        jacobians.push_back(contact_jacobian(point, normal, center));
        diags.push_back(
          config.rho +
          config.weight.complementarity * contact.feature.gap *
            contact.feature.gap);
      }
      out.contact_forces.resize(count);
      for (Vector6 const& wrench : disturbance_wrenches(config.wrench_scale)) {
        admm_forces_t const solved =
          solve_admm_forces(jacobians, diags, wrench, config);
        out.iters += static_cast<std::size_t>(solved.iters);
        Vector6 residual = wrench;
        Eigen::Matrix<Scalar, 6, 7> d_residual =
          Eigen::Matrix<Scalar, 6, 7>::Zero();
        for (std::size_t i = 0; i < count; ++i) {
          force_contact_t const& contact = contacts[i];
          Vector3 const& normal = contact.feature.normal;
          Vector3 const arm = contact.feature.point_second - center;
          Vector3 const F = frames[i] * solved.forces[i];
          residual.head<3>() += F;
          residual.tail<3>() += arm.cross(F);

          matrix3x7_t const d_point =
            contact.feature.d_point_second.leftCols<6>() * contact.body_jac;
          matrix3x7_t const d_normal =
            contact.feature.d_normal.leftCols<6>() * contact.body_jac;
          matrix3x7_t const d_force =
            (F.dot(normal) * Matrix3::Identity() - normal * F.transpose()) *
            d_normal;
          d_residual.topRows<3>() += d_force;
          d_residual.bottomRows<3>() += skew(arm) * d_force - skew(F) * d_point;

          Scalar const gap = contact.feature.gap;
          out.cost += 0.5 * diags[i] * F.squaredNorm();
          out.grad += config.weight.complementarity * gap * F.squaredNorm() *
            (contact.feature.d_gap.leftCols<6>() * contact.body_jac).transpose();
          out.contact_forces[i] = F;
        }
        out.cost += 0.5 * residual.dot(weight.cwiseProduct(residual));
        out.grad += d_residual.transpose() * weight.cwiseProduct(residual);
      }
      return out;
    }

  }  // namespace

  namespace {

    struct penalty_forces_t {
      // World-frame forces, three entries per contact.
      Eigen::VectorXd forces;
      std::size_t iters = 0;
      std::size_t evaluations = 0;
    };

    // Buffers shared by the wrenches of one refinement.
    struct newton_workspace_t {
      force_evaluation_t point;
      force_evaluation_t trial;
      Eigen::MatrixXd H;
      Eigen::LDLT<Eigen::MatrixXd> ldlt;
      Eigen::VectorXd step;
      Eigen::VectorXd trial_forces;
    };

    // Damped Newton from zero with bracketing and a curvature line search.
    penalty_forces_t newton_forces(
      force_model_t const& model, std::vector<force_contact_t> const& contacts,
      Vector6 const& wrench, grasp_force_config_t const& config,
      newton_workspace_t& work) {
      constexpr int max_iters = 100;
      constexpr int max_interval_iters = 50;
      constexpr int max_line_iters = 50;
      constexpr Scalar grad_tol = 1e-12;
      constexpr Scalar line_tol = 1e-6;

      penalty_forces_t out;
      Eigen::Index const count = static_cast<Eigen::Index>(contacts.size());
      force_evaluation_t& point = work.point;
      force_evaluation_t& trial = work.trial;
      Eigen::MatrixXd& H = work.H;
      Eigen::LDLT<Eigen::MatrixXd>& ldlt = work.ldlt;
      Eigen::VectorXd& step = work.step;
      Eigen::VectorXd& trial_forces = work.trial_forces;
      Eigen::VectorXd forces = Eigen::VectorXd::Zero(3 * count);
      for (int iter = 0; iter < max_iters; ++iter) {
        evaluate_forces(model, forces, contacts, wrench, config, true, point);
        ++out.iters;
        ++out.evaluations;
        if (point.grad.norm() < grad_tol) {
          break;
        }

        H = 0.5 * (point.hess + point.hess.transpose());
        H.diagonal().array() += config.damping;
        ldlt.compute(H);
        if (ldlt.info() == Eigen::Success) {
          step = ldlt.solve(-point.grad);
        } else {
          step = -point.grad;
        }
        if (!step.allFinite()) {
          step = -point.grad;
        }

        Scalar low = 0.0;
        Scalar high = 1.0;
        bool found_interval = false;
        for (int interval_iter = 0; interval_iter < max_interval_iters;
             ++interval_iter) {
          trial_forces = forces + high * step;
          evaluate_forces(
            model, trial_forces, contacts, wrench, config, false, trial);
          ++out.evaluations;
          if (step.dot(trial.grad) > 0.0) {
            found_interval = true;
            break;
          }
          high *= 2.0;
        }
        if (!found_interval) {
          break;
        }

        Scalar alpha = 0.5 * (low + high);
        for (int line_iter = 0; line_iter < max_line_iters; ++line_iter) {
          trial_forces = forces + alpha * step;
          evaluate_forces(
            model, trial_forces, contacts, wrench, config, true, trial);
          ++out.evaluations;
          Scalar const dir_grad = step.dot(trial.grad);
          if (std::abs(dir_grad) < line_tol) {
            forces = trial_forces;
            break;
          }
          if (dir_grad > 0.0) {
            high = alpha;
          } else {
            low = alpha;
          }
          Scalar const dir_hess = step.dot(trial.hess * step);
          Scalar const candidate = alpha - dir_grad / dir_hess;
          alpha = candidate > low && candidate < high ? candidate
                                                      : 0.5 * (low + high);
          if (alpha == 0.0) {
            break;
          }
        }
      }
      out.forces = std::move(forces);
      return out;
    }

  }  // namespace

  force_refinement_t refine_contact_forces(
    std::vector<force_contact_t> const& contacts, Vector3 const& center,
    grasp_force_config_t const& config) {
    if (config.solver == grasp_force_solver_e::cone_admm) {
      return refine_admm(contacts, center, config);
    }
    force_refinement_t out;
    Eigen::Index const count = static_cast<Eigen::Index>(contacts.size());
    force_model_t const model = make_force_model(contacts, center, config);
    newton_workspace_t work;
    for (Vector6 const& wrench : disturbance_wrenches(config.wrench_scale)) {
      penalty_forces_t const solved =
        newton_forces(model, contacts, wrench, config, work);
      out.iters += solved.iters;
      out.evaluations += solved.evaluations;
      Eigen::VectorXd const& forces = solved.forces;

      Matrix6 const& W = model.W;
      Vector6 total = Vector6::Zero();
      for (Eigen::Index i = 0; i < count; ++i) {
        total += model.maps[static_cast<std::size_t>(i)] *
          forces.segment<3>(3 * i);
      }
      Vector6 const residual = wrench + total;
      out.cost += config.weight.wrench * 0.5 * residual.dot(W * residual);
      for (Eigen::Index i = 0; i < count; ++i) {
        force_contact_t const& contact = contacts[static_cast<std::size_t>(i)];
        Vector3 const force = forces.segment<3>(3 * i);
        matrix67_t S = matrix67_t::Zero();
        S.topRows<3>() = skew(force) *
          contact.feature.d_point_second.leftCols<6>() * contact.body_jac;
        out.grad += config.weight.wrench * S.transpose() * W * residual;

        Scalar const gap = contact.feature.gap;
        out.cost +=
          config.weight.complementarity * 0.5 * gap * gap * force.squaredNorm();
        out.grad += config.weight.complementarity * gap * force.squaredNorm() *
          (contact.feature.d_gap.leftCols<6>() * contact.body_jac).transpose();

        cone_projection_t const projection =
          project_friction_cone(force, contact.feature.normal, config.friction);
        Vector3 const cone_residual = force - projection.force;
        out.cost += config.weight.cone * 0.5 * cone_residual.squaredNorm();
        out.grad += config.weight.cone *
          -(projection.d_force_d_normal *
            contact.feature.d_normal.leftCols<6>() * contact.body_jac)
             .transpose() *
          cone_residual;
      }

      out.contact_forces.resize(contacts.size());
      for (Eigen::Index i = 0; i < count; ++i) {
        out.contact_forces[static_cast<std::size_t>(i)] =
          forces.segment<3>(3 * i);
      }
    }
    return out;
  }

}  // namespace stacking_core::grasp_detail
