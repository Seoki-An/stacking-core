#include "../../src/posegen/force_graph.hpp"

#include <cmath>
#include <stdexcept>

using namespace stacking_core;
using namespace stacking_core::posegen_detail;

int main() {
  // A boundary support and a ground plane must produce the same force problem.
  // The boundary copy has zero equilibrium weight but shares regularization.
  for (auto method : {posegen_force_solver_e::graph_admm,
                      posegen_force_solver_e::interior_point,
                      posegen_force_solver_e::augmented_lagrangian}) {
    for (Scalar rho : {0.005, 0.1}) {
      for (bool pair : {false, true}) {
        posegen_config_t config;
        config.objective.rho = rho;
        config.objective.k_comp = 0;
        config.objective.k_wrench = Matrix6::Identity();
        config.force_solver.method = method;
        config.force_solver.max_iters = 20000;
        config.force_solver.tol_abs = 1e-9;
        config.force_solver.tol_rel = 1e-10;
        ForceGraph graph(config, EntityId {1});
        graph.add_node(EntityId {1}, 1, false);
        Matrix36 jac = Matrix36::Zero();
        jac.leftCols<3>().setIdentity();
        if (pair) {
          graph.add_node(EntityId {2}, 1, true);
          graph.add_edge<force_factor_e::pair_contact>(
            {EntityId {1}, EntityId {2}}, {jac, -jac},
            {Vector3::Zero(), Vector3::Zero()},
            {Vector3::UnitZ(), -Vector3::UnitZ()}, 0, 0.5,
            Matrix3::Identity());
        } else {
          graph.add_edge<force_factor_e::ground_contact>(
            {EntityId {1}}, {jac}, {Vector3::Zero()}, {Vector3::UnitZ()},
            0, 0.5, Matrix3::Identity());
        }
        auto const result = graph.solve();
        if (!result.converged)
          throw std::runtime_error("contact regularization force did not converge");
        Scalar const exact = config.objective.gravity / (1 + rho);
        Vector3 const force = graph.nodes().at(EntityId {1}).force->head<3>();
        if ((force - exact * Vector3::UnitZ()).norm() > 1e-6)
          throw std::runtime_error("contact copies changed effective rho");
        Scalar reg = 0;
        for (auto const& [id, node] : graph.nodes()) {
          reg += 0.5 * rho *
            node.force->dot(node.reg_scale.asDiagonal() * *node.force);
        }
        if (std::abs(reg - 0.5 * rho * exact * exact) > 1e-6)
          throw std::runtime_error("regularization is not per physical contact");
      }
    }
  }
}
