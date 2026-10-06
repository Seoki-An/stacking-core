#include "physical_force.hpp"

#include "scene_state.hpp"

#include <stacking_core/collision/broad_phase.hpp>
#include <stacking_core/collision/middle_phase.hpp>
#include <stacking_core/collision/narrow_phase.hpp>
#include <stacking_core/sceneid/evaluation.hpp>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace stacking_core::sceneid_detail {
namespace {

using Matrix63 = Eigen::Matrix<Scalar, 6, 3>;

contact_key_t contact_key(collision_pair_t const& pair) {
  return {pair.first.entity.value(), pair.first.geometry.value(),
          pair.second.entity.value(), pair.second.geometry.value()};
}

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
  force_evaluation_t result;
  result.gaps = screen_sceneid_gaps(problem, config, poses);
  auto snapshot = posed_snapshot(problem, poses);
  std::vector<EntityId> ids;
  ids.reserve(snapshot->bodyCount());
  for (std::size_t i = 0; i < snapshot->bodyCount(); ++i) {
    ids.push_back(snapshot->body(i).id());
  }
  SceneView full {snapshot, std::move(ids)};
  auto body_pairs = bounding_volume_broad_phase(full, config.contact_band);
  auto geometry_pairs = bounding_volume_middle_phase(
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
    diffable_contact_feature_t feature = compute_diffable_contact(
      *snapshot, pair);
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
    result.features.push_back(std::move(feature));
  }

  std::size_t const count = contacts.size();
  Eigen::Index const dim = static_cast<Eigen::Index>(3 * count);
  contact_cone_qp_t qp;
  qp.hessian = Eigen::MatrixXd::Zero(dim, dim);
  qp.linear = Eigen::VectorXd::Zero(dim);
  qp.friction.reserve(count);
  qp.eps = 1e-9;
  Scalar const g_norm = config.gravity.norm();
  Scalar mass_sum = 0.0;
  for (sceneid_stone_t const& stone : problem.stones) {
    mass_sum += snapshot->body(stone.entity).model().inertial().mass;
  }
  Scalar const force_scale = mass_sum / problem.stones.size() * g_norm;
  Scalar const inv_force_sq = 1.0 / (force_scale * force_scale);
  for (contact_t const& contact : contacts) {
    qp.friction.push_back(contact.friction);
  }

  result.net_wrench.resize(problem.stones.size(), Vector6::Zero());
  for (std::size_t i = 0; i < problem.stones.size(); ++i) {
    BodyInstance const& body = snapshot->body(problem.stones[i].entity);
    Vector6 const gravity = gravity_wrench(body, config.gravity);
    result.net_wrench[i] = gravity;
    Scalar const normalizer = body.model().inertial().mass * g_norm;
    Matrix6 weight = Matrix6::Identity();
    weight.topLeftCorner<3, 3>() /= normalizer * normalizer;
    weight.bottomRightCorner<3, 3>() /=
      normalizer * normalizer * config.pose_length_scale *
      config.pose_length_scale;
    std::vector<std::pair<std::size_t, Matrix63>> incident;
    for (std::size_t e = 0; e < count; ++e) {
      if (contacts[e].feature.pair.first.entity == body.id()) {
        incident.emplace_back(e, contacts[e].jac[0]);
      }
      if (contacts[e].feature.pair.second.entity == body.id()) {
        incident.emplace_back(e, contacts[e].jac[1]);
      }
    }
    result.cost += 0.5 * config.equilibrium_weight *
      gravity.dot(weight * gravity);
    for (auto const& [e, jac] : incident) {
      qp.linear.segment<3>(static_cast<Eigen::Index>(3 * e)) +=
        config.equilibrium_weight * jac.transpose() * weight * gravity;
      for (auto const& [other, other_jac] : incident) {
        qp.hessian.block<3, 3>(static_cast<Eigen::Index>(3 * e),
                               static_cast<Eigen::Index>(3 * other)) +=
          config.equilibrium_weight * jac.transpose() * weight * other_jac;
      }
    }
  }
  for (std::size_t e = 0; e < count; ++e) {
    Scalar const positive_gap = std::max(
      0.0, contacts[e].feature.gap - config.complementarity_gap);
    Scalar const comp = config.complementarity_weight *
      positive_gap * positive_gap /
      (config.contact_band * config.contact_band);
    qp.hessian.block<3, 3>(static_cast<Eigen::Index>(3 * e),
                           static_cast<Eigen::Index>(3 * e)).diagonal()
      .array() += (comp + config.force_regularization) * inv_force_sq;
  }

  Eigen::VectorXd forces = Eigen::VectorXd::Zero(dim);
  for (std::size_t e = 0; e < count; ++e) {
    auto const iter = warm.find(contact_key(contacts[e].feature.pair));
    if (iter != warm.end()) {
      forces.segment<3>(static_cast<Eigen::Index>(3 * e)) = iter->second;
    }
  }
  result.stats = solve_contact_cone_qp(qp, forces, config.force_solver);
  result.converged = result.stats.converged && forces.allFinite();
  if (!result.converged) return result;
  result.cost += 0.5 * forces.dot(qp.hessian * forces) + qp.linear.dot(forces);
  result.contacts.reserve(count);
  for (std::size_t e = 0; e < count; ++e) {
    Vector3 const local = forces.segment<3>(static_cast<Eigen::Index>(3 * e));
    Vector3 const world = contacts[e].activity * contacts[e].frame * local;
    result.warm.emplace(contact_key(contacts[e].feature.pair), local);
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
  }
  if (!std::isfinite(result.cost)) {
    result.converged = false;
  }
  return result;
}

} // namespace stacking_core::sceneid_detail
