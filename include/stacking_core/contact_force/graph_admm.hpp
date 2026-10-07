#pragma once

#include <stacking_core/contact_force/cone_qp.hpp>

#include <array>
#include <vector>

namespace stacking_core {

// Each body holds one force copy per incident contact and minimizes
//   0.5 (jac' f + load)' weight (jac' f + load) + 0.5 f' diag(diag) f
// over its copies. A pair contact has a copy on each body, kept equal by
// consensus; every copy lies in the smoothed friction cone
// sqrt(f_t1^2 + f_t2^2 + eps^2) <= friction * f_n. The state persists between
// solves, so a caller warm starts by keeping or restoring it.
struct contact_graph_body_t {
  Matrix6 weight = Matrix6::Zero();
  Eigen::Matrix<Scalar, Eigen::Dynamic, 6> jac; // Three rows per copy.
  Eigen::VectorXd q;                            // jac * weight * load.
  Eigen::VectorXd diag;                         // One entry per row.
  std::vector<Vector3> force;
  std::vector<Vector3> consensus_dual;
  std::vector<Vector4> contact_dual;
};

struct contact_graph_contact_t {
  std::size_t copies = 1; // One, or two for a pair contact.
  std::array<std::size_t, 2> body {};
  std::array<std::size_t, 2> slot {}; // Copy index within each body.
  Scalar friction = 0.0;
  Vector3 force = Vector3::Zero(); // Consensus force of the copies.
  std::array<Vector4, 2> auxiliary {Vector4::Zero(), Vector4::Zero()};
};

struct contact_graph_t {
  std::vector<contact_graph_body_t> bodies;
  std::vector<contact_graph_contact_t> contacts;
  Scalar eps = 1e-8;
};

struct contact_graph_admm_stats_t {
  Scalar beta_contact = 0.0;
  Scalar beta_consensus = 0.0;
  int beta_updates = 0;
  int factorizations = 0;
};

// Graph ADMM: per-body Woodbury solves, cone projections, and residual
// balancing of both penalties every beta_update_interval iterations.
[[nodiscard]] contact_force_stats_t solve_contact_graph_admm(
  contact_graph_t& graph, contact_force_config_t const& config,
  contact_graph_admm_stats_t* admm_stats = nullptr);

} // namespace stacking_core
