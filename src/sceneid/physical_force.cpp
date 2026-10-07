#include "physical_force.hpp"

#include "scan.hpp"
#include "scene_state.hpp"

#include <stacking_core/collision/broad_phase.hpp>
#include <stacking_core/collision/middle_phase.hpp>
#include <stacking_core/collision/narrow_phase.hpp>
#include <stacking_core/contact_force/graph_admm.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace stacking_core::sceneid_detail {
namespace {

using Matrix63 = Eigen::Matrix<Scalar, 6, 3>;

Matrix3 contact_frame(Vector3 const& normal) {
  Vector3 const tangent = normal.unitOrthogonal().normalized();
  Matrix3 frame;
  frame << tangent, normal.cross(tangent), normal;
  return frame;
}

Scalar contact_activity(Scalar gap, Scalar band) {
  if (gap <= 0.5 * band) return 1.0;
  if (gap >= band) return 0.0;
  Scalar const t = 2.0 * gap / band - 1.0;
  return 1.0 - t * t * (3.0 - 2.0 * t);
}

Scalar contact_activity_derivative(Scalar gap, Scalar band) {
  if (gap <= 0.5 * band || gap >= band) return 0.0;
  Scalar const t = 2.0 * gap / band - 1.0;
  return -12.0 * t * (1.0 - t) / band;
}

Vector6 gravity_wrench(BodyInstance const& body, Vector3 const& gravity) {
  inertial_t const& inertial = body.model().inertial();
  Matrix3 const R = body.frameFromBody().orientation.toRotationMatrix();
  Vector3 const force = inertial.mass * gravity;
  Vector6 wrench;
  wrench << force,
    inertial.body_from_inertial.position.cross(R.transpose() * force);
  return wrench;
}

Matrix63 force_wrench_jac(
  BodyInstance const& body, Vector3 const& point, Matrix3 const& frame,
  Scalar activity, Scalar sign) {
  Matrix3 const R = body.frameFromBody().orientation.toRotationMatrix();
  Matrix63 jac;
  jac.topRows<3>() = sign * activity * frame;
  jac.bottomRows<3>() = sign * activity * R.transpose() *
                        skew(point - body.frameFromBody().position) * frame;
  return jac;
}

bool supports_force(geometry_type_e first, geometry_type_e second) {
  return (first == geometry_type_e::dsf_vert &&
          second == geometry_type_e::dsf_vert) ||
         (first == geometry_type_e::plane &&
          second == geometry_type_e::dsf_vert) ||
         (first == geometry_type_e::dsf_vert &&
          second == geometry_type_e::plane);
}

} // namespace

force_evaluation_t evaluate_physical_force(
  sceneid_problem_t const& problem, sceneid_config_t const& config,
  std::span<pose_t const> poses, force_warm_t const& warm) {
  (void) validate_and_resolve_poses(problem, config, poses);
  force_evaluation_t result;
  auto const snapshot = posed_snapshot(problem, poses);
  SceneView const full = full_view(snapshot);
  auto const body_pairs = bounding_volume_broad_phase(full, config.contact_band);
  auto const geometry_pairs = bounding_volume_middle_phase(
    full, body_pairs, config.contact_band);
  std::unordered_map<EntityId, std::size_t> stone_index;
  for (std::size_t i = 0; i < problem.stones.size(); ++i) {
    stone_index.emplace(problem.stones[i].entity, i);
  }

  struct contact_t {
    diffable_contact_feature_t feature;
    Matrix3 frame;
    Scalar friction;
    Scalar activity;
    std::array<Matrix63, 2> jac;
  };
  // Every queried pair, including those beyond the band, so the gap screen
  // below can reuse them.
  std::vector<diffable_contact_feature_t> queried;
  queried.reserve(geometry_pairs.size());
  std::vector<contact_t> contacts;
  for (collision_pair_t const& pair : geometry_pairs) {
    bool const first_stone = stone_index.contains(pair.first.entity);
    bool const second_stone = stone_index.contains(pair.second.entity);
    if (!first_stone && !second_stone) continue;
    if ((!problem.scene.contains(pair.first.entity) && !first_stone) ||
        (!problem.scene.contains(pair.second.entity) && !second_stone)) {
      throw std::invalid_argument("sceneid nearby collider is outside the solve view");
    }
    BodyInstance const& first = snapshot->body(pair.first.entity);
    BodyInstance const& second = snapshot->body(pair.second.entity);
    Geometry const& first_geom = first.model().geometry(pair.first.geometry);
    Geometry const& second_geom = second.model().geometry(pair.second.geometry);
    if (!supports_force(first_geom.type(), second_geom.type())) continue;
    diffable_contact_feature_t const& feature = queried.emplace_back(
      compute_diffable_contact(*snapshot, pair));
    if (!std::isfinite(feature.gap) || !feature.d_gap.allFinite() ||
        !feature.normal.allFinite() || !feature.point_first.allFinite() ||
        !feature.point_second.allFinite()) {
      throw std::runtime_error("sceneid contact derivative is nonfinite");
    }
    if (feature.gap >= config.contact_band) continue;
    Scalar const a = first_geom.material().friction;
    Scalar const b = second_geom.material().friction;
    if (!std::isfinite(a) || !std::isfinite(b) || a <= 0.0 || b <= 0.0) {
      throw std::invalid_argument(
        "sceneid contact friction must be positive");
    }
    Scalar const friction = 2.0 * a * b / (a + b);
    Scalar const activity = contact_activity(feature.gap,
                                              config.contact_band);
    Matrix3 const frame = contact_frame(feature.normal);
    contacts.push_back(contact_t {
      .feature = feature,
      .frame = frame,
      .friction = friction,
      .activity = activity,
      .jac = {
        force_wrench_jac(first, feature.point_first, frame, activity, -1.0),
        force_wrench_jac(second, feature.point_second, frame, activity, 1.0),
      },
    });
    result.features.push_back(feature);
  }
  std::map<contact_key_t, contact_feature_t const*> known;
  for (diffable_contact_feature_t const& feature : queried) {
    known.emplace(contact_key(feature.pair), &feature);
  }
  result.gaps = screen_gaps(full, config.penetration_tolerance, known);

  // Graph ADMM with one force copy per stone side of a contact; static
  // supports hold no copy. Forces are in units of the mean stone weight, and
  // a pair contact splits its diagonal between its two copies.
  std::size_t const count = contacts.size();
  Scalar const g_norm = config.gravity.norm();
  Scalar mass_sum = 0.0;
  for (sceneid_stone_t const& stone : problem.stones) {
    mass_sum += snapshot->body(stone.entity).model().inertial().mass;
  }
  Scalar const force_scale = mass_sum / problem.stones.size() * g_norm;
  contact_graph_t graph;
  graph.eps = 1e-4;
  graph.bodies.resize(problem.stones.size());
  graph.contacts.resize(count);
  std::vector<Scalar> diag(count);
  for (std::size_t e = 0; e < count; ++e) {
    contact_graph_contact_t& node = graph.contacts[e];
    node.copies = 0;
    node.friction = contacts[e].friction;
    for (int side = 0; side < 2; ++side) {
      EntityId const id = side == 0 ? contacts[e].feature.pair.first.entity :
                                      contacts[e].feature.pair.second.entity;
      auto const iter = stone_index.find(id);
      if (iter == stone_index.end()) continue;
      contact_graph_body_t& body = graph.bodies[iter->second];
      node.body[node.copies] = iter->second;
      node.slot[node.copies] = body.force.size();
      body.force.push_back(Vector3::Zero());
      body.consensus_dual.push_back(Vector3::Zero());
      body.contact_dual.push_back(Vector4::Zero());
      ++node.copies;
    }
    Scalar const positive_gap = std::max(
      0.0, contacts[e].feature.gap - config.complementarity_gap);
    diag[e] = config.complementarity_weight * positive_gap * positive_gap /
      (config.contact_band * config.contact_band) +
      config.force_regularization;
    auto const iter = warm.find(contact_key(contacts[e].feature.pair));
    if (iter == warm.end()) continue;
    node.force = iter->second.force;
    for (std::size_t idx = 0; idx < node.copies; ++idx) {
      contact_graph_body_t& body = graph.bodies[node.body[idx]];
      body.force[node.slot[idx]] = iter->second.copy_force[idx];
      body.consensus_dual[node.slot[idx]] = iter->second.consensus_dual[idx];
      body.contact_dual[node.slot[idx]] = iter->second.contact_dual[idx];
      node.auxiliary[idx] = iter->second.auxiliary[idx];
    }
  }

  result.net_wrench.resize(problem.stones.size(), Vector6::Zero());
  std::vector<Matrix6> weights(problem.stones.size());
  for (std::size_t i = 0; i < problem.stones.size(); ++i) {
    BodyInstance const& body = snapshot->body(problem.stones[i].entity);
    result.net_wrench[i] = gravity_wrench(body, config.gravity);
    Scalar const normalizer = body.model().inertial().mass * g_norm;
    weights[i] = Matrix6::Identity();
    weights[i].topLeftCorner<3, 3>() /= normalizer * normalizer;
    weights[i].bottomRightCorner<3, 3>() /=
      normalizer * normalizer * config.pose_length_scale *
      config.pose_length_scale;
    contact_graph_body_t& node = graph.bodies[i];
    node.weight = config.equilibrium_weight * weights[i];
    node.jac.resize(static_cast<Eigen::Index>(3 * node.force.size()), 6);
    node.diag.resize(node.jac.rows());
  }
  for (std::size_t e = 0; e < count; ++e) {
    contact_graph_contact_t const& node = graph.contacts[e];
    for (std::size_t idx = 0; idx < node.copies; ++idx) {
      contact_graph_body_t& body = graph.bodies[node.body[idx]];
      int const side = problem.stones[node.body[idx]].entity ==
        contacts[e].feature.pair.first.entity ? 0 : 1;
      Eigen::Index const row = static_cast<Eigen::Index>(3 * node.slot[idx]);
      body.jac.middleRows<3>(row) =
        force_scale * contacts[e].jac[side].transpose();
      body.diag.segment<3>(row).setConstant(
        diag[e] / static_cast<Scalar>(node.copies));
    }
  }
  for (std::size_t i = 0; i < problem.stones.size(); ++i) {
    contact_graph_body_t& node = graph.bodies[i];
    node.q = node.jac * node.weight * result.net_wrench[i];
  }

  result.stats = solve_contact_graph_admm(graph, config.force_solver);
  Eigen::VectorXd forces(static_cast<Eigen::Index>(3 * count));
  for (std::size_t e = 0; e < count; ++e) {
    forces.segment<3>(static_cast<Eigen::Index>(3 * e)) =
      force_scale * graph.contacts[e].force;
  }
  result.converged = result.stats.converged && forces.allFinite();
  if (!result.converged) return result;
  result.contacts.reserve(count);
  for (std::size_t e = 0; e < count; ++e) {
    contact_graph_contact_t const& node = graph.contacts[e];
    Vector3 const local = forces.segment<3>(static_cast<Eigen::Index>(3 * e));
    Vector3 const world = contacts[e].activity * contacts[e].frame * local;
    contact_warm_t& saved = result.warm[contact_key(contacts[e].feature.pair)];
    saved.force = node.force;
    for (std::size_t idx = 0; idx < node.copies; ++idx) {
      contact_graph_body_t const& body = graph.bodies[node.body[idx]];
      saved.copy_force[idx] = body.force[node.slot[idx]];
      saved.consensus_dual[idx] = body.consensus_dual[node.slot[idx]];
      saved.contact_dual[idx] = body.contact_dual[node.slot[idx]];
      saved.auxiliary[idx] = node.auxiliary[idx];
    }
    result.contacts.push_back(sceneid_force_contact_t {
      .pair = contacts[e].feature.pair,
      .gap = contacts[e].feature.gap,
      .activity = contacts[e].activity,
      .force = world,
    });
    for (int side = 0; side < 2; ++side) {
      EntityId id = side == 0 ? contacts[e].feature.pair.first.entity :
                               contacts[e].feature.pair.second.entity;
      auto const iter = stone_index.find(id);
      if (iter != stone_index.end()) {
        result.net_wrench[iter->second] += contacts[e].jac[side] * local;
      }
    }
    result.cost += 0.5 * diag[e] *
      (local / force_scale).squaredNorm();
  }
  for (std::size_t i = 0; i < problem.stones.size(); ++i) {
    result.cost += 0.5 * config.equilibrium_weight *
      result.net_wrench[i].dot(weights[i] * result.net_wrench[i]);
  }

  // Envelope gradient of the minimized cost. The cones do not depend on the
  // poses, so at the force optimum only the explicit pose dependence of the
  // net wrench residuals and complementarity weights remains. The tangent
  // basis is a gauge of the isotropic cone, so it rotates minimally with the
  // normal. Columns are scene translation and right body rotation.
  std::vector<Vector6> covector(problem.stones.size());
  result.grad.assign(problem.stones.size(), Vector6::Zero());
  for (std::size_t i = 0; i < problem.stones.size(); ++i) {
    BodyInstance const& body = snapshot->body(problem.stones[i].entity);
    covector[i] = config.equilibrium_weight * weights[i] * result.net_wrench[i];
    inertial_t const& inertial = body.model().inertial();
    Vector3 const gravity_body = body.frameFromBody().orientation.conjugate() *
      (inertial.mass * config.gravity);
    result.grad[i].tail<3>() +=
      (skew(inertial.body_from_inertial.position) * skew(gravity_body))
        .transpose() * covector[i].tail<3>();
  }
  for (std::size_t e = 0; e < count; ++e) {
    contact_t const& contact = contacts[e];
    diffable_contact_feature_t const& feature = contact.feature;
    Vector3 const local = forces.segment<3>(static_cast<Eigen::Index>(3 * e));
    Vector3 const direction = contact.frame * local;
    Vector3 const force = contact.activity * direction;
    Vector3 force_covector = Vector3::Zero();
    Eigen::Matrix<Scalar, 1, 12> grad = Eigen::Matrix<Scalar, 1, 12>::Zero();
    std::size_t index[2];
    for (int side = 0; side < 2; ++side) {
      EntityId const id = side == 0 ? feature.pair.first.entity :
                                      feature.pair.second.entity;
      auto const iter = stone_index.find(id);
      index[side] = iter == stone_index.end() ? problem.stones.size() :
                                                iter->second;
      if (iter == stone_index.end()) continue;
      Scalar const sign = side == 0 ? -1.0 : 1.0;
      pose_t const& pose = snapshot->body(id).frameFromBody();
      Vector3 const arm = (side == 0 ? feature.point_first :
                                       feature.point_second) - pose.position;
      Vector6 const& lambda = covector[iter->second];
      Vector3 const torque_covector = pose.orientation * lambda.tail<3>();
      Vector3 const point_covector = force.cross(torque_covector);
      force_covector += sign * (lambda.head<3>() + torque_covector.cross(arm));
      grad += sign * point_covector.transpose() *
        (side == 0 ? feature.d_point_first : feature.d_point_second);
      grad.middleCols<3>(6 * side) -= sign * point_covector.transpose();
      grad.middleCols<3>(6 * side + 3) += sign * lambda.tail<3>()
        .cross(pose.orientation.conjugate() * arm.cross(force)).transpose();
    }
    Scalar const positive_gap = std::max(
      0.0, feature.gap - config.complementarity_gap);
    Scalar const d_comp = 2.0 * config.complementarity_weight * positive_gap /
      (config.contact_band * config.contact_band);
    grad += (contact_activity_derivative(feature.gap, config.contact_band) *
               force_covector.dot(direction) +
             0.5 * (local / force_scale).squaredNorm() * d_comp) *
            feature.d_gap;
    grad += contact.activity *
      direction.cross(force_covector).cross(feature.normal).transpose() *
      feature.d_normal;
    for (int side = 0; side < 2; ++side) {
      if (index[side] < problem.stones.size()) {
        result.grad[index[side]] += grad.middleCols<6>(6 * side).transpose();
      }
    }
  }
  if (!std::isfinite(result.cost)) {
    result.converged = false;
  }
  return result;
}

} // namespace stacking_core::sceneid_detail
