#include <stacking_core/contact_force/graph_admm.hpp>

#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <vector>

namespace stacking_core {
namespace {

using vector_map_t = Eigen::Map<Eigen::VectorXd>;

Vector4 project_cone(Vector4 const& f, Scalar friction) {
  Scalar const r = f.head<3>().norm();
  Scalar n = f[3];
  if (n < -friction * r) {
    return Vector4::Zero();
  }
  if (r < friction * n) {
    return f;
  }
  n = (friction * r + n) / (friction * friction + 1.0);
  Vector4 out;
  out << friction * n * f.head<3>().normalized(), n;
  return out;
}

Vector4 expand_force(Vector3 const& force, Scalar eps) {
  return Vector4 {force[0], force[1], eps, force[2]};
}

Vector3 reduce_force(Vector4 const& force) {
  return Vector3 {force[0], force[1], force[3]};
}

// Per-body iteration storage. The right-hand side and penalty diagonal are
// written per copy by the contacts and read as one vector by the body.
struct scratch_t {
  std::vector<Vector3> lhs_scale;
  std::vector<Vector3> rhs;
  Eigen::VectorXd d_inv;
  Eigen::Matrix<Scalar, Eigen::Dynamic, 6> d_inv_jac;
  Eigen::PartialPivLU<Matrix6> capacitance_lu;
  Eigen::VectorXd dual_res;
};

} // namespace

contact_force_stats_t solve_contact_graph_admm(
  contact_graph_t& graph, contact_force_config_t const& config,
  contact_graph_admm_stats_t* admm_stats) {
  contact_graph_admm_stats_t admm;
  std::vector<scratch_t> scratch(graph.bodies.size());
  for (std::size_t i = 0; i < graph.bodies.size(); ++i) {
    std::size_t const count = graph.bodies[i].force.size();
    scratch[i].lhs_scale.assign(count, Vector3::Zero());
    scratch[i].rhs.assign(count, Vector3::Zero());
  }

  Scalar beta_contact = config.beta_contact;
  Scalar beta_consensus = config.beta_consensus;
  admm.beta_contact = beta_contact;
  admm.beta_consensus = beta_consensus;
  bool lhs_dirty = true;
  contact_force_stats_t stats;
  stats.converged = false;
  for (int iter = 0; iter < config.max_iters; ++iter) {
    Scalar dual_res = 0.0;
    Scalar primal_res = 0.0;
    Scalar primal_scale = 1e-3;
    Scalar dual_scale = 1e-3;

    for (contact_graph_contact_t& contact : graph.contacts) {
      auto force = [&](std::size_t idx) -> Vector3& {
        return graph.bodies[contact.body[idx]].force[contact.slot[idx]];
      };
      auto consensus_dual = [&](std::size_t idx) -> Vector3& {
        return graph.bodies[contact.body[idx]]
          .consensus_dual[contact.slot[idx]];
      };
      if (contact.copies == 1) {
        contact.force = force(0);
      } else {
        contact.force =
          (force(0) + consensus_dual(0) / beta_consensus +
           force(1) + consensus_dual(1) / beta_consensus) /
          2.0;
      }
      for (std::size_t idx = 0; idx < contact.copies; ++idx) {
        scratch_t& body = scratch[contact.body[idx]];
        Vector3& rhs = body.rhs[contact.slot[idx]];
        Vector3& lhs_scale = body.lhs_scale[contact.slot[idx]];
        rhs = reduce_force(
          beta_contact * contact.auxiliary[idx] -
          graph.bodies[contact.body[idx]].contact_dual[contact.slot[idx]]);
        lhs_scale.setConstant(beta_contact);
        if (contact.copies == 2) {
          rhs += beta_consensus * contact.force - consensus_dual(idx);
          lhs_scale.array() += beta_consensus;
        }
      }
    }

    for (std::size_t i = 0; i < graph.bodies.size(); ++i) {
      contact_graph_body_t& body = graph.bodies[i];
      scratch_t& work = scratch[i];
      if (body.jac.rows() == 0) {
        continue;
      }
      Eigen::Index const rows = body.jac.rows();
      vector_map_t lhs_scale(work.lhs_scale.front().data(), rows);
      vector_map_t rhs(work.rhs.front().data(), rows);
      vector_map_t force(body.force.front().data(), rows);
      vector_map_t consensus_dual(body.consensus_dual.front().data(), rows);
      vector_map_t const contact_dual(
        body.contact_dual.front().data(), 4 * (rows / 3));
      if (lhs_dirty) {
        work.d_inv = (body.diag.array() + lhs_scale.array()).inverse();
        work.d_inv_jac = work.d_inv.asDiagonal() * body.jac;
        Matrix6 capacitance = Matrix6::Identity();
        capacitance.noalias() +=
          body.weight * (body.jac.transpose() * work.d_inv_jac);
        work.capacitance_lu.compute(capacitance);
        ++admm.factorizations;
      }
      rhs -= body.q;
      Vector6 const proj = work.capacitance_lu.solve(
        body.weight * (work.d_inv_jac.transpose() * rhs));
      force = work.d_inv.array() * rhs.array();
      force.noalias() -= work.d_inv_jac * proj;

      work.dual_res = rhs;
      work.dual_res.array() -= lhs_scale.array() * force.array();
      dual_scale = std::max(
        dual_scale,
        std::max(
          work.dual_res.cwiseAbs().maxCoeff(),
          body.q.cwiseAbs().maxCoeff()));
      work.dual_res += body.q;
      work.dual_res += consensus_dual;
      for (Eigen::Index idx = 0; 3 * idx < work.dual_res.size(); ++idx) {
        work.dual_res[3 * idx] += contact_dual[4 * idx];
        work.dual_res[3 * idx + 1] += contact_dual[4 * idx + 1];
        work.dual_res[3 * idx + 2] += contact_dual[4 * idx + 3];
      }
      dual_res += work.dual_res.norm();
    }
    lhs_dirty = false;

    for (contact_graph_contact_t& contact : graph.contacts) {
      for (std::size_t idx = 0; idx < contact.copies; ++idx) {
        contact_graph_body_t& body = graph.bodies[contact.body[idx]];
        Vector3 const& force = body.force[contact.slot[idx]];
        Vector3& consensus_dual = body.consensus_dual[contact.slot[idx]];
        Vector4& contact_dual = body.contact_dual[contact.slot[idx]];
        Vector4 const expanded = expand_force(force, graph.eps);
        contact.auxiliary[idx] = expanded + contact_dual / beta_contact;
        contact.auxiliary[idx] = project_cone(
          contact.auxiliary[idx], contact.friction);
        if (contact.copies == 2) {
          consensus_dual += beta_consensus * (force - contact.force);
        }
        contact_dual += beta_contact * (expanded - contact.auxiliary[idx]);

        primal_res += (force - contact.force).norm();
        primal_res += (expanded - contact.auxiliary[idx]).norm();
        primal_scale = std::max(primal_scale, force.cwiseAbs().maxCoeff());
        primal_scale = std::max(
          primal_scale, contact.auxiliary[idx].cwiseAbs().maxCoeff());
        dual_scale = std::max(
          dual_scale,
          std::max(
            consensus_dual.cwiseAbs().maxCoeff(),
            contact_dual.cwiseAbs().maxCoeff()));
      }
    }

    if ((iter + 1) % config.beta_update_interval == 0) {
      Scalar const primal_ratio =
        primal_scale > 0.0 ? primal_res / primal_scale : 0.0;
      Scalar const dual_ratio =
        dual_scale > 0.0 ? dual_res / dual_scale : 0.0;
      Scalar const beta_ratio = dual_ratio > 0.0
        ? std::sqrt(primal_ratio / dual_ratio)
        : 1.0;
      if (std::isfinite(beta_ratio) && beta_ratio > 0.0) {
        beta_consensus *= beta_ratio;
        beta_contact *= beta_ratio;
        ++admm.beta_updates;
        admm.beta_contact = beta_contact;
        admm.beta_consensus = beta_consensus;
        lhs_dirty = true;
      }
    }
    Scalar const primal_tol =
      config.tol_abs + config.tol_rel * primal_scale;
    Scalar const dual_tol = config.tol_abs + config.tol_rel * dual_scale;
    stats.iters = iter + 1;
    stats.primal_residual = primal_res;
    stats.dual_residual = dual_res;
    if (primal_res < primal_tol && dual_res < dual_tol) {
      stats.converged = true;
      break;
    }
  }
  if (admm_stats != nullptr) {
    *admm_stats = admm;
  }
  return stats;
}

} // namespace stacking_core
