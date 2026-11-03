#include "force_graph.hpp"

#include "cone_qp.hpp"

#include <stacking_core/contact_force/graph_admm.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

namespace stacking_core::posegen_detail {
namespace {

// Gradient of the smoothed friction cone that project_cone() enforces,
// sqrt(f_0^2 + f_1^2 + eps^2) - friction * f_2, in contact coordinates
// ordered (tangent_first, tangent_second, normal). The denominator is the
// smoothed tangential magnitude, so it must not mix in the normal component.
Vector3 cone_grad(Vector3 const& f, Scalar friction, Scalar eps) {
  Vector3 out;
  out << f.head<2>() / Vector3 {f[0], f[1], eps}.norm(), -friction;
  return out;
}

bool valid_mass(Scalar mass) {
  return std::isfinite(mass) && mass > 0.0;
}

}  // namespace

ForceGraph::ForceGraph(
  posegen_config_t const& config, EntityId candidate)
    : config_(config), candidate_(candidate) {
}

void ForceGraph::clear() {
  nodes_.clear();
  edges<force_factor_e::ground_contact>().clear();
  edges<force_factor_e::pair_contact>().clear();
}

void ForceGraph::add_node(EntityId id, Scalar mass, bool boundary) {
  force_graph::node_t& node = nodes_[id];
  node.mass = mass;
  node.raw_mass = mass;
  node.boundary = boundary;
}

template <force_factor_e factor>
force_graph::edge_t<factor>& ForceGraph::add_edge(
  typename force_graph::edge_t<factor>::entity_array_t const& entities,
  typename force_graph::edge_t<factor>::jac_array_t const& jac,
  typename force_graph::edge_t<factor>::point_array_t const& points,
  typename force_graph::edge_t<factor>::point_array_t const& normals,
  Scalar gap,
  Scalar friction,
  Matrix3 const& contact_from_force) {
  auto iter = edges<factor>().emplace(
    entities, force_graph::edge_t<factor> {});
  force_graph::edge_t<factor>& edge = iter->second;
  for (std::size_t idx = 0; idx < edge.cardinality; ++idx) {
    force_graph::node_t& node = nodes_.at(entities[idx]);
    node.lhs_scale_storage.push_back(Vector3::Zero());
    node.rhs_storage.push_back(Vector3::Zero());
    node.force_storage.push_back(Vector3::Zero());
    node.consensus_dual_storage.push_back(Vector3::Zero());
    node.contact_dual_storage.push_back(Vector4::Zero());
    edge.node_indices[idx] = node.lhs_scale_storage.size() - 1;
  }
  edge.jac = jac;
  edge.gap = gap;
  edge.friction = friction;
  edge.representative_force.setZero();
  for (Vector4& auxiliary : edge.auxiliary) {
    auxiliary.setZero();
  }
  edge.contact_multiplier = 0.0;
  edge.contact_point = points;
  edge.contact_normal = normals;
  edge.contact_from_force = contact_from_force;
  return edge;
}

template <force_factor_e factor>
void ForceGraph::remove_edges(
  typename force_graph::edge_t<factor>::entity_array_t const& entities) {
  while (true) {
    auto iter = edges<factor>().find(entities);
    if (iter == edges<factor>().end()) {
      return;
    }
    auto const removed_indices = iter->second.node_indices;
    edges<factor>().erase(iter);
    for (std::size_t idx = 0; idx < removed_indices.size(); ++idx) {
      EntityId const id = entities[idx];
      std::size_t const removed = removed_indices[idx];
      force_graph::node_t& node = nodes_.at(id);
      node.lhs_scale_storage.erase(node.lhs_scale_storage.begin() + removed);
      node.rhs_storage.erase(node.rhs_storage.begin() + removed);
      node.force_storage.erase(node.force_storage.begin() + removed);
      node.consensus_dual_storage.erase(
        node.consensus_dual_storage.begin() + removed);
      node.contact_dual_storage.erase(
        node.contact_dual_storage.begin() + removed);
      for_each_factor([&]<force_factor_e other>() {
        for (auto& [other_ids, edge] : edges<other>()) {
          for (std::size_t other_idx = 0;
               other_idx < edge.cardinality;
               ++other_idx) {
            if (other_ids[other_idx] == id &&
                edge.node_indices[other_idx] > removed) {
              --edge.node_indices[other_idx];
            }
          }
        }
      });
    }
  }
}

void ForceGraph::init() {
  Scalar total_mass = 0.0;
  int mass_count = 0;
  for (auto const& [id, node] : nodes_) {
    static_cast<void>(id);
    if (valid_mass(node.raw_mass)) {
      total_mass += node.raw_mass;
      ++mass_count;
    }
  }
  Scalar const mass_scale =
    mass_count > 0 && total_mass > 0.0 ? total_mass / mass_count : 1.0;

  for (auto& [id, node] : nodes_) {
    static_cast<void>(id);
    node.mass = valid_mass(node.raw_mass)
      ? node.raw_mass / mass_scale
      : node.raw_mass;
    node.jac.resize(0, Eigen::NoChange);
    node.gap.resize(0);
    node.reg_scale.resize(0);
    std::size_t const count = node.lhs_scale_storage.size();
    if (count == 0) {
      node.lhs_scale.reset();
      node.rhs.reset();
      node.force.reset();
      node.consensus_dual.reset();
      node.contact_dual.reset();
      continue;
    }
    node.lhs_scale = std::make_unique<force_graph::node_t::vector_map_t>(
      node.lhs_scale_storage.front().data(), 3 * count);
    node.rhs = std::make_unique<force_graph::node_t::vector_map_t>(
      node.rhs_storage.front().data(), 3 * count);
    node.force = std::make_unique<force_graph::node_t::vector_map_t>(
      node.force_storage.front().data(), 3 * count);
    node.consensus_dual =
      std::make_unique<force_graph::node_t::vector_map_t>(
        node.consensus_dual_storage.front().data(), 3 * count);
    node.contact_dual =
      std::make_unique<force_graph::node_t::vector_map_t>(
        node.contact_dual_storage.front().data(), 4 * count);
  }

  for_each_factor([&]<force_factor_e factor>() {
    for (auto& [entities, edge] : edges<factor>()) {
      bool const scene_edge = std::none_of(
        entities.begin(), entities.end(),
        [&](EntityId id) { return id == candidate_; });
      for (std::size_t idx = 0; idx < edge.cardinality; ++idx) {
        force_graph::node_t& node = nodes_.at(entities[idx]);
        std::size_t const node_idx = edge.node_indices[idx];
        Eigen::Index const rows = static_cast<Eigen::Index>(3 * (node_idx + 1));
        if (node.jac.rows() < rows) {
          node.jac.conservativeResize(rows, Eigen::NoChange);
          node.gap.conservativeResize(rows);
          node.reg_scale.conservativeResize(rows);
        }
        node.jac.middleRows<3>(3 * node_idx) = edge.jac[idx];
        node.reg_scale.segment<3>(3 * node_idx).setConstant(
          1.0 / edge.cardinality);
        if (scene_edge) {
          node.gap.segment<3>(3 * node_idx).setZero();
        } else {
          Scalar const gap = std::max(
            edge.gap - config_.objective.eps_comp, Scalar {0.0});
          node.gap.segment<3>(3 * node_idx).setConstant(gap * gap);
        }
        edge.force[idx] = &node.force_storage[node_idx];
        edge.consensus_dual[idx] =
          &node.consensus_dual_storage[node_idx];
        edge.contact_dual[idx] = &node.contact_dual_storage[node_idx];
        edge.lhs_scale[idx] = &node.lhs_scale_storage[node_idx];
        edge.rhs[idx] = &node.rhs_storage[node_idx];
      }
    }
  });
}

force_graph::state_t ForceGraph::save_state() {
  force_graph::state_t state;
  for (auto const& [id, node] : nodes_) {
    static_cast<void>(id);
    state.force.push_back(node.force_storage);
    state.consensus_dual.push_back(node.consensus_dual_storage);
    state.contact_dual.push_back(node.contact_dual_storage);
  }
  for_each_factor([&]<force_factor_e factor>() {
    for (auto const& [entities, edge] : edges<factor>()) {
      static_cast<void>(entities);
      std::array<Vector4, 2> auxiliary {Vector4::Zero(), Vector4::Zero()};
      std::copy(edge.auxiliary.begin(), edge.auxiliary.end(),
                auxiliary.begin());
      state.auxiliary.push_back(auxiliary);
      state.representative_force.push_back(edge.representative_force);
      state.contact_multiplier.push_back(edge.contact_multiplier);
    }
  });
  state.interior_point_forces = interior_point_forces_;
  return state;
}

// Copies into the existing storage, which the edges point into.
void ForceGraph::restore_state(force_graph::state_t const& state) {
  std::size_t index = 0;
  for (auto& [id, node] : nodes_) {
    static_cast<void>(id);
    std::copy(state.force[index].begin(), state.force[index].end(),
              node.force_storage.begin());
    std::copy(state.consensus_dual[index].begin(),
              state.consensus_dual[index].end(),
              node.consensus_dual_storage.begin());
    std::copy(state.contact_dual[index].begin(),
              state.contact_dual[index].end(),
              node.contact_dual_storage.begin());
    ++index;
  }
  index = 0;
  for_each_factor([&]<force_factor_e factor>() {
    for (auto& [entities, edge] : edges<factor>()) {
      static_cast<void>(entities);
      std::copy_n(state.auxiliary[index].begin(), edge.cardinality,
                  edge.auxiliary.begin());
      edge.representative_force = state.representative_force[index];
      edge.contact_multiplier = state.contact_multiplier[index];
      ++index;
    }
  });
  interior_point_forces_ = state.interior_point_forces;
}

posegen_force_solver_stats_t ForceGraph::solve() {
  init();
  admm_stats_ = {};
  posegen_objective_config_t const& obj = config_.objective;
  posegen_force_solver_stats_t stats;

  if (obj.k_wrench.cwiseAbs().maxCoeff() == 0.0 && obj.k_comp == 0.0) {
    for (auto& [id, node] : nodes_) {
      static_cast<void>(id);
      if (node.force) {
        node.force->setZero();
        node.consensus_dual->setZero();
        node.contact_dual->setZero();
      }
    }
    for_each_factor([&]<force_factor_e factor>() {
      for (auto& [entities, edge] : edges<factor>()) {
        static_cast<void>(entities);
        edge.representative_force.setZero();
        for (Vector4& auxiliary : edge.auxiliary) {
          auxiliary.setZero();
        }
        edge.contact_multiplier = 0.0;
      }
    });
    return stats;
  }

  Matrix6 const zero_wrench = Matrix6::Zero();
  auto node_wrench = [&](force_graph::node_t const& node) -> Matrix6 const& {
    return node.boundary ? zero_wrench : obj.k_wrench;
  };
  Vector6 gravity;
  gravity << 0.0, 0.0, -obj.gravity, 0.0, 0.0, 0.0;
  for (auto& [id, node] : nodes_) {
    if (node.jac.rows() == 0) {
      continue;
    }
    node.lhs_diag_base = obj.rho * node.reg_scale;
    if (id == candidate_) {
      node.lhs_diag_base.array() += obj.k_comp * node.gap.array();
    }
    node.q = node.jac * node_wrench(node) * node.mass * gravity;
    if ((node.load.array() != 0.0).any()) {
      node.q += node.jac * node_wrench(node) * node.load;
    }
  }

  stats = config_.force_solver.method == posegen_force_solver_e::graph_admm
    ? solve_graph_admm()
    : solve_per_contact();

  for_each_factor([&]<force_factor_e factor>() {
    for (auto& [entities, edge] : edges<factor>()) {
      Vector3 force_diff = Vector3::Zero();
      for (std::size_t idx = 0; idx < edge.cardinality; ++idx) {
        force_graph::node_t const& node = nodes_.at(entities[idx]);
        // The copies sum to one rho per physical contact; complementarity
        // is carried only by the candidate's copy.
        force_diff += node.lhs_diag_base.segment<3>(3 * edge.node_indices[idx])
          .cwiseProduct(edge.representative_force);
        if (node.boundary) {
          continue;
        }
        force_diff += edge.jac[idx] * obj.k_wrench *
          force_graph::net_wrench(node, gravity);
      }
      Vector3 const grad = cone_grad(
        edge.representative_force, edge.friction, obj.eps_cone);
      // A cone multiplier is nonnegative; an inexact solve can leave a small
      // negative estimate on a contact strictly inside its cone.
      edge.contact_multiplier = std::max(
        -grad.dot(force_diff) / grad.squaredNorm(), Scalar {0.0});
    }
  });
  return stats;
}


// Copies the nodes and edges into the shared graph solver in the order this
// graph iterates them, ground contacts first, and copies the state back.
posegen_force_solver_stats_t ForceGraph::solve_graph_admm() {
  posegen_objective_config_t const& obj = config_.objective;
  Matrix6 const zero_wrench = Matrix6::Zero();
  contact_graph_t graph;
  graph.eps = obj.eps_cone;
  std::map<EntityId, std::size_t> body_index;
  for (auto const& [id, node] : nodes_) {
    body_index.emplace(id, graph.bodies.size());
    graph.bodies.push_back(contact_graph_body_t {
      .weight = node.boundary ? zero_wrench : obj.k_wrench,
      .jac = node.jac,
      .q = node.q,
      .diag = node.lhs_diag_base,
      .force = node.force_storage,
      .consensus_dual = node.consensus_dual_storage,
      .contact_dual = node.contact_dual_storage,
    });
  }
  for_each_factor([&]<force_factor_e factor>() {
    for (auto const& [entities, edge] : edges<factor>()) {
      contact_graph_contact_t contact {
        .copies = edge.cardinality,
        .friction = edge.friction,
        .force = edge.representative_force,
      };
      for (std::size_t idx = 0; idx < edge.cardinality; ++idx) {
        contact.body[idx] = body_index.at(entities[idx]);
        contact.slot[idx] = edge.node_indices[idx];
        contact.auxiliary[idx] = edge.auxiliary[idx];
      }
      graph.contacts.push_back(contact);
    }
  });

  contact_graph_admm_stats_t admm;
  posegen_force_solver_stats_t const stats = force_stats(
    solve_contact_graph_admm(graph, force_config(config_.force_solver), &admm));
  admm_stats_ = {
    .beta_contact = admm.beta_contact,
    .beta_consensus = admm.beta_consensus,
    .beta_updates = admm.beta_updates,
    .factorizations = admm.factorizations,
  };

  // Node maps and edge pointers refer to the existing storage.
  for (auto& [id, node] : nodes_) {
    contact_graph_body_t const& body = graph.bodies[body_index.at(id)];
    std::copy(body.force.begin(), body.force.end(),
              node.force_storage.begin());
    std::copy(body.consensus_dual.begin(), body.consensus_dual.end(),
              node.consensus_dual_storage.begin());
    std::copy(body.contact_dual.begin(), body.contact_dual.end(),
              node.contact_dual_storage.begin());
  }
  std::size_t index = 0;
  for_each_factor([&]<force_factor_e factor>() {
    for (auto& [entities, edge] : edges<factor>()) {
      static_cast<void>(entities);
      contact_graph_contact_t const& contact = graph.contacts[index++];
      edge.representative_force = contact.force;
      for (std::size_t idx = 0; idx < edge.cardinality; ++idx) {
        edge.auxiliary[idx] = contact.auxiliary[idx];
      }
    }
  });
  return stats;
}

// Solves the same subproblem directly over one force per contact, with the
// interior-point or augmented Lagrangian solver. Node forces are written back
// afterwards so every downstream consumer -- the cone KKT multiplier below, the
// reported contact forces, the pose gradient -- sees the layout it expects and
// cannot tell which solver produced it.
posegen_force_solver_stats_t ForceGraph::solve_per_contact() {
  posegen_objective_config_t const& obj = config_.objective;
  Matrix6 const zero_wrench = Matrix6::Zero();
  auto node_wrench = [&](force_graph::node_t const& node) -> Matrix6 const& {
    return node.boundary ? zero_wrench : obj.k_wrench;
  };

  std::map<std::pair<EntityId, std::size_t>, std::size_t> slot_to_contact;
  cone_qp_problem_t problem;
  problem.eps = obj.eps_cone;
  // The augmented Lagrangian starts from each edge's previous force and cone
  // multiplier, which the objective has already matched to this contact set.
  std::vector<Vector3> warm_forces;
  std::vector<Scalar> warm_multipliers;
  std::size_t contact_count = 0;
  for_each_factor([&]<force_factor_e factor>() {
    for (auto& [entities, edge] : edges<factor>()) {
      for (std::size_t idx = 0; idx < edge.cardinality; ++idx) {
        slot_to_contact[{entities[idx], edge.node_indices[idx]}] =
          contact_count;
      }
      problem.friction.push_back(edge.friction);
      warm_forces.push_back(edge.representative_force);
      warm_multipliers.push_back(
        std::isfinite(edge.contact_multiplier)
          ? std::max(edge.contact_multiplier, Scalar {0.0})
          : 0.0);
      ++contact_count;
    }
  });

  Eigen::Index const dim = static_cast<Eigen::Index>(3 * contact_count);
  problem.hessian = Eigen::MatrixXd::Zero(dim, dim);
  problem.linear = Eigen::VectorXd::Zero(dim);
  for (auto& [id, node] : nodes_) {
    if (node.jac.rows() == 0) {
      continue;
    }
    Eigen::Index const slots = node.jac.rows() / 3;
    Eigen::MatrixXd block =
      node.jac * node_wrench(node) * node.jac.transpose();
    block.diagonal() += node.lhs_diag_base;
    for (Eigen::Index a = 0; a < slots; ++a) {
      Eigen::Index const row = static_cast<Eigen::Index>(
        3 * slot_to_contact.at({id, static_cast<std::size_t>(a)}));
      problem.linear.segment<3>(row) += node.q.segment<3>(3 * a);
      for (Eigen::Index b = 0; b < slots; ++b) {
        Eigen::Index const col = static_cast<Eigen::Index>(
          3 * slot_to_contact.at({id, static_cast<std::size_t>(b)}));
        problem.hessian.block<3, 3>(row, col) +=
          block.block<3, 3>(3 * a, 3 * b);
      }
    }
  }

  Eigen::VectorXd alm_forces;
  Eigen::VectorXd alm_multipliers;
  posegen_force_solver_stats_t stats;
  if (config_.force_solver.method == posegen_force_solver_e::interior_point) {
    stats = solve_cone_qp(problem, interior_point_forces_, config_.force_solver);
  } else {
    alm_forces.resize(dim);
    alm_multipliers.resize(static_cast<Eigen::Index>(contact_count));
    for (std::size_t e = 0; e < contact_count; ++e) {
      alm_forces.segment<3>(static_cast<Eigen::Index>(3 * e)) = warm_forces[e];
      alm_multipliers[static_cast<Eigen::Index>(e)] = warm_multipliers[e];
    }
    stats = solve_cone_alm(
      problem, alm_forces, alm_multipliers, config_.force_solver);
  }
  Eigen::VectorXd const& forces =
    config_.force_solver.method == posegen_force_solver_e::interior_point
    ? interior_point_forces_
    : alm_forces;

  for (auto& [id, node] : nodes_) {
    static_cast<void>(id);
    if (node.force) {
      node.force->setZero();
      node.consensus_dual->setZero();
      node.contact_dual->setZero();
    }
  }
  for_each_factor([&]<force_factor_e factor>() {
    for (auto& [entities, edge] : edges<factor>()) {
      Eigen::Index const row = static_cast<Eigen::Index>(
        3 * slot_to_contact.at({entities[0], edge.node_indices[0]}));
      edge.representative_force = forces.segment<3>(row);
      for (std::size_t idx = 0; idx < edge.cardinality; ++idx) {
        *edge.force[idx] = edge.representative_force;
        edge.auxiliary[idx] = Vector4 {
          edge.representative_force[0],
          edge.representative_force[1],
          obj.eps_cone,
          edge.representative_force[2]};
      }
    }
  });
  return stats;
}

template force_graph::edge_t<force_factor_e::ground_contact>&
ForceGraph::add_edge<force_factor_e::ground_contact>(
  force_graph::edge_t<force_factor_e::ground_contact>::entity_array_t const&,
  force_graph::edge_t<force_factor_e::ground_contact>::jac_array_t const&,
  force_graph::edge_t<force_factor_e::ground_contact>::point_array_t const&,
  force_graph::edge_t<force_factor_e::ground_contact>::point_array_t const&,
  Scalar,
  Scalar,
  Matrix3 const&);

template force_graph::edge_t<force_factor_e::pair_contact>&
ForceGraph::add_edge<force_factor_e::pair_contact>(
  force_graph::edge_t<force_factor_e::pair_contact>::entity_array_t const&,
  force_graph::edge_t<force_factor_e::pair_contact>::jac_array_t const&,
  force_graph::edge_t<force_factor_e::pair_contact>::point_array_t const&,
  force_graph::edge_t<force_factor_e::pair_contact>::point_array_t const&,
  Scalar,
  Scalar,
  Matrix3 const&);

template void ForceGraph::remove_edges<force_factor_e::ground_contact>(
  force_graph::edge_t<force_factor_e::ground_contact>::entity_array_t const&);

template void ForceGraph::remove_edges<force_factor_e::pair_contact>(
  force_graph::edge_t<force_factor_e::pair_contact>::entity_array_t const&);

}  // namespace stacking_core::posegen_detail
