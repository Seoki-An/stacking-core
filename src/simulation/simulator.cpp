#include <stacking_core/simulation/simulator.hpp>

#include "constraint_solver.hpp"
#include "validation.hpp"

#include <stacking_core/collision.hpp>
#include <stacking_core/contact.hpp>
#include <stacking_core/geometry/dsf_vert.hpp>
#include <stacking_core/simulation/integrator.hpp>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace stacking_core {
namespace {

using simulation_detail::constraint_factor_t;
using simulation_detail::constraint_node_t;
using simulation_detail::factor_id_t;
using simulation_detail::factor_kind_e;
using simulation_detail::matrix_6x_t;
using simulation_detail::matrix_x6_t;
using simulation_detail::vector_x_t;

// diffsim's pair rule: the larger of the two bodies' ratios.
Scalar contact_error_reduction_ratio(
  simulation_contact_config_t const& config,
  EntityId first,
  EntityId second) {
  auto ratio_of = [&](EntityId id) {
    auto const found = config.body_error_reduction_ratio.find(id);
    return found == config.body_error_reduction_ratio.end()
      ? config.error_reduction_ratio
      : found->second;
  };
  return std::max(ratio_of(first), ratio_of(second));
}

Vector6 vectorized(motion_t const& motion) {
  Vector6 out;
  out << motion.linear, motion.angular;
  return out;
}

motion_t motion_from(Vector6 const& value) {
  return motion_t {
    .linear = value.head<3>(),
    .angular = value.tail<3>(),
  };
}

std::shared_ptr<SceneSnapshot const> copy_snapshot(
  SceneSnapshot const& scene) {
  std::vector<BodyInstance> bodies;
  bodies.reserve(scene.bodyCount());
  for (std::size_t i = 0; i < scene.bodyCount(); ++i) {
    BodyInstance const& body = scene.body(i);
    bodies.emplace_back(body_instance_config_t {
      .id = body.id(),
      .model = body.modelPtr(),
      .frame_from_body = body.frameFromBody(),
      .motion = body.motion(),
      .mobility = body.mobility(),
    });
  }
  return std::make_shared<SceneSnapshot>(scene_snapshot_config_t {
    .frame = scene.frame(),
    .bodies = std::move(bodies),
  });
}

Vector6 known_motion(BodyInstance const& body) {
  if (body.mobility() == mobility_e::static_body) {
    return Vector6::Zero();
  }
  return vectorized(body.motion());
}

Matrix6 mass_matrix(BodyInstance const& body) {
  inertial_t const& inertial = body.model().inertial();
  Matrix3 const R_fb = body.frameFromBody().orientation.toRotationMatrix();
  Matrix3 const R_bi =
    inertial.body_from_inertial.orientation.toRotationMatrix();
  Matrix3 const I_body = R_bi * inertial.inertia * R_bi.transpose();
  Matrix3 const A =
    -R_fb * skew(inertial.body_from_inertial.position);

  Matrix6 M = Matrix6::Zero();
  M.topLeftCorner<3, 3>() = inertial.mass * Matrix3::Identity();
  M.topRightCorner<3, 3>() = inertial.mass * A;
  M.bottomLeftCorner<3, 3>() = inertial.mass * A.transpose();
  M.bottomRightCorner<3, 3>() =
    I_body + inertial.mass * A.transpose() * A;
  return M;
}

Vector6 com_force(
  BodyInstance const& body, Vector3 const& force) {
  inertial_t const& inertial = body.model().inertial();
  Matrix3 const R_fb = body.frameFromBody().orientation.toRotationMatrix();
  Matrix3 const A =
    -R_fb * skew(inertial.body_from_inertial.position);
  Vector6 out;
  out << force, A.transpose() * force;
  return out;
}

Matrix36 point_velocity_jac(
  BodyInstance const& body, Vector3 const& point_frame) {
  pose_t const& frame_from_body = body.frameFromBody();
  Matrix3 const R_fb = frame_from_body.orientation.toRotationMatrix();
  Matrix36 J;
  J << Matrix3::Identity(),
    -R_fb * skew(R_fb.transpose() *
      (point_frame - frame_from_body.position));
  return J;
}

elliptical_contact_patch_t estimate_patch(
  SceneSnapshot const& scene,
  contact_t const& contact,
  simulation_contact_config_t const& config) {
  elliptical_contact_patch_t patch;
  if (contact.feature.gap >= config.patch_eps) {
    return patch;
  }

  Geometry const& geom_1 = scene.body(contact.feature.pair.first.entity)
    .model().geometry(contact.feature.pair.first.geometry);
  Geometry const& geom_2 = scene.body(contact.feature.pair.second.entity)
    .model().geometry(contact.feature.pair.second.geometry);
  bool const dsf_1 = geom_1.type() == geometry_type_e::dsf_vert;
  bool const dsf_2 = geom_2.type() == geometry_type_e::dsf_vert;
  if (!dsf_1 && !dsf_2) {
    return patch;
  }

  Eigen::Matrix<Scalar, 3, 2> const T =
    contact.frame.frameFromContact().leftCols<2>();
  auto projected_curvature = [&](Geometry const& geom,
                                 BodyInstance const& body,
                                 Vector3 const& dir) {
    auto const& dsf = static_cast<DsfVertGeometry const&>(geom);
    Matrix3 const ds_dx =
      dsf.diffable_support(dir, body.frameFromBody()).ds_dx;
    return (T.transpose() * ds_dx * T +
      config.patch_damping * Eigen::Matrix2d::Identity()).eval();
  };

  Scalar a = 0.0;
  Scalar b = 0.0;
  Vector3 axis_a = T.col(0);
  Scalar const depth = config.patch_eps - contact.feature.gap;
  if (dsf_1 && dsf_2) {
    Eigen::Matrix2d const H_1 = projected_curvature(
      geom_1,
      scene.body(contact.feature.pair.first.entity),
      contact.feature.normal);
    Eigen::Matrix2d const H_2 = projected_curvature(
      geom_2,
      scene.body(contact.feature.pair.second.entity),
      -contact.feature.normal);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> const eig {
      (H_1.inverse() + H_2.inverse()) / depth};
    if (eig.info() == Eigen::Success && eig.eigenvalues().minCoeff() > 0.0) {
      a = std::sqrt(2.0 / eig.eigenvalues()[0]);
      b = std::sqrt(2.0 / eig.eigenvalues()[1]);
      axis_a = T * eig.eigenvectors().col(0);
    }
  } else {
    Geometry const& geom = dsf_1 ? geom_1 : geom_2;
    BodyInstance const& body = scene.body(
      dsf_1
        ? contact.feature.pair.first.entity
        : contact.feature.pair.second.entity);
    Vector3 const dir = dsf_1
      ? contact.feature.normal
      : -contact.feature.normal;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> const eig {
      projected_curvature(geom, body, dir) * depth};
    if (eig.info() == Eigen::Success && eig.eigenvalues().minCoeff() > 0.0) {
      a = std::sqrt(2.0 * eig.eigenvalues()[1]);
      b = std::sqrt(2.0 * eig.eigenvalues()[0]);
      axis_a = T * eig.eigenvectors().col(1);
    }
  }
  if (std::isfinite(a) && std::isfinite(b) && a >= b && b >= 0.0) {
    patch.semi_axis_first = a;
    patch.semi_axis_second = b;
  }
  patch.axis_first = axis_a.normalized();
  patch.axis_second = contact.frame.normal.cross(patch.axis_first);
  return patch;
}

constraint_factor_t make_contact_factor(
  SceneSnapshot const& scene,
  contact_t const& contact,
  simulation_config_t const& config,
  Scalar dt) {
  BodyInstance const& body_1 =
    scene.body(contact.feature.pair.first.entity);
  BodyInstance const& body_2 =
    scene.body(contact.feature.pair.second.entity);
  Matrix3 const R_cf = contact.frame.frameFromContact().transpose();
  Matrix36 const J_point_1 =
    point_velocity_jac(body_1, contact.feature.point_first);
  Matrix36 const J_point_2 =
    point_velocity_jac(body_2, contact.feature.point_second);

  bool const use_6d = config.contact.model ==
    simulation_contact_model_e::limit_surface_6d;
  bool const use_4d = use_6d || config.contact.model ==
    simulation_contact_model_e::limit_surface_4d;
  Eigen::Index const dim = use_6d ? 6 : use_4d ? 4 : 3;
  elliptical_contact_patch_t patch;
  if (use_4d) {
    patch = estimate_patch(scene, contact, config.contact);
  }

  // Rows 3-5 are relative angular velocities about the normal and the patch
  // axes: torsion and the two tipping moments.
  Eigen::Matrix3d axes;
  axes << contact.feature.normal.transpose(),
    patch.axis_first.transpose(),
    patch.axis_second.transpose();
  // Moment rows are scaled by the length L that gives them the impulse
  // response of the force rows, L^2 * sum 1/I = sum 1/m, so the solver
  // resolves moments and forces to the same accuracy. Their impulses are
  // moment / L; the projection divides its lengths by L to match.
  Scalar inv_mass = 0.0;
  Scalar inv_inertia = 0.0;
  for (BodyInstance const* body : {&body_1, &body_2}) {
    if (body->isDynamic()) {
      inertial_t const& inertial = body->model().inertial();
      inv_mass += 1.0 / inertial.mass;
      inv_inertia += 3.0 / inertial.inertia.trace();
    }
  }
  Scalar const length = std::sqrt(inv_mass / inv_inertia);

  matrix_x6_t C_1 = matrix_x6_t::Zero(dim, 6);
  matrix_x6_t C_2 = matrix_x6_t::Zero(dim, 6);
  C_1.topRows<3>() = R_cf * J_point_1;
  C_2.topRows<3>() = R_cf * J_point_2;
  if (use_4d) {
    Eigen::Index const rows = dim - 3;
    C_1.bottomRightCorner(rows, 3) = -length * axes.topRows(rows) *
      body_1.frameFromBody().orientation.toRotationMatrix();
    C_2.bottomRightCorner(rows, 3) = -length * axes.topRows(rows) *
      body_2.frameFromBody().orientation.toRotationMatrix();
  }

  vector_x_t error = vector_x_t::Zero(dim);
  error[2] = contact_error_reduction_ratio(
    config.contact, body_1.id(), body_2.id()) * contact.feature.gap;
  constraint_factor_t factor {
    .id = factor_id_t {
      .kind = use_6d ? factor_kind_e::contact_6d
        : use_4d ? factor_kind_e::contact_4d
                 : factor_kind_e::contact_3d,
      .first = body_1.id(),
      .second = body_2.id(),
      .first_geometry = contact.feature.pair.first.geometry,
      .second_geometry = contact.feature.pair.second.geometry,
    },
    .hard_inequality = true,
    .entities = {},
    .jacobians = {},
    .error = std::move(error),
    .projector = {},
    .basis = matrix_6x_t::Zero(6, dim),
  };
  // Rows 0-2 are forces along the contact frame; any further rows are moments
  // about the normal and then the patch axes.
  factor.basis.topLeftCorner<3, 3>() = contact.frame.frameFromContact();
  if (use_4d) {
    factor.basis.bottomRightCorner(3, dim - 3) =
      axes.topRows(dim - 3).transpose();
  }

  matrix_x6_t const J_1 = -dt * C_1;
  matrix_x6_t const J_2 = dt * C_2;
  if (body_1.isDynamic()) {
    factor.entities.push_back(body_1.id());
    factor.jacobians.push_back(J_1);
  } else {
    factor.error += J_1 * known_motion(body_1);
  }
  if (body_2.isDynamic()) {
    factor.entities.push_back(body_2.id());
    factor.jacobians.push_back(J_2);
  } else {
    factor.error += J_2 * known_motion(body_2);
  }

  if (use_4d) {
    Scalar torsional_friction =
      torsional_friction_coefficient(contact.friction, patch);
    if (contact.friction > 0.0) {
      torsional_friction = std::max(
        torsional_friction, std::numeric_limits<Scalar>::epsilon());
    }
    patch.semi_axis_first /= length;
    patch.semi_axis_second /= length;
    factor.projector =
      [friction = contact.friction,
       torsional_friction = torsional_friction / length,
       patch,
       use_6d,
       projection = config.contact.projection](vector_x_t const& v) {
        if (use_6d) {
          Vector6 const projected = project_limit_surface_6d_impulse(
            v.head<6>(), friction, torsional_friction, patch, projection);
          return vector_x_t {projected};
        }
        Vector4 const projected = project_limit_surface_impulse(
          v.head<4>(), friction, torsional_friction, projection);
        return vector_x_t {projected};
      };
  } else {
    factor.projector = [friction = contact.friction](vector_x_t const& v) {
      Vector3 const projected = project_coulomb_impulse(v.head<3>(), friction);
      return vector_x_t {projected};
    };
  }
  return factor;
}

bool has_diffable_contact(SceneSnapshot const& scene, collision_pair_t pair) {
  geometry_type_e const type_1 = scene.body(pair.first.entity)
    .model().geometry(pair.first.geometry).type();
  geometry_type_e const type_2 = scene.body(pair.second.entity)
    .model().geometry(pair.second.geometry).type();
  bool const dsf_1 = type_1 == geometry_type_e::dsf_vert;
  bool const dsf_2 = type_2 == geometry_type_e::dsf_vert;
  return (dsf_1 && dsf_2) ||
    (dsf_1 && type_2 == geometry_type_e::plane) ||
    (type_1 == geometry_type_e::plane && dsf_2);
}

// Velocity Jacobian of the support point predicted after the step:
//   ds/dq = Jc + ds/dn * D,  D = d dir/dq + [0, skew(dir) R],
// where D turns the support direction in the body frame. Uncapped, this is
// the narrow phase's d_point. With the patch cap, each tangential curvature
// radius of ds/dn is limited to the patch radius along its eigen-direction,
// r(e) = a b / sqrt((e.q_a)^2 b^2 + (e.q_b)^2 a^2). Non-DSF sides keep d_point.
Matrix36 next_point_jac(
  BodyInstance const& body,
  GeometryId geometry,
  contact_t const& contact,
  Vector3 const& point,
  Vector3 const& dir,
  Matrix36 const& d_dir,
  Matrix36 const& d_point,
  elliptical_contact_patch_t const* patch) {
  Geometry const& geom = body.model().geometry(geometry);
  if (patch == nullptr || geom.type() != geometry_type_e::dsf_vert) {
    return d_point;
  }
  auto const& dsf = static_cast<DsfVertGeometry const&>(geom);
  Matrix3 const ds_dx = dsf.diffable_support(dir, body.frameFromBody()).ds_dx;
  Eigen::Matrix<Scalar, 3, 2> const T =
    contact.frame.frameFromContact().leftCols<2>();
  Eigen::Matrix2d const H = T.transpose() * ds_dx * T;
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> const eig {
    0.5 * (H + H.transpose())};
  if (eig.info() != Eigen::Success) {
    return d_point;
  }
  Scalar const a = patch->semi_axis_first;
  Scalar const b = patch->semi_axis_second;
  Eigen::Vector2d radius = eig.eigenvalues();
  for (int i = 0; i < 2; ++i) {
    Vector3 const e = T * eig.eigenvectors().col(i);
    Scalar const along_a = e.dot(patch->axis_first);
    Scalar const along_b = e.dot(patch->axis_second);
    Scalar const denom = std::sqrt(
      along_a * along_a * b * b + along_b * along_b * a * a);
    radius[i] = std::min(radius[i], denom > 0.0 ? a * b / denom : 0.0);
  }
  Eigen::Matrix2d const H_cap = eig.eigenvectors() * radius.asDiagonal() *
    eig.eigenvectors().transpose();
  Matrix36 D = d_dir;
  D.rightCols<3>() +=
    skew(dir) * body.frameFromBody().orientation.toRotationMatrix();
  return point_velocity_jac(body, point) + T * H_cap * T.transpose() * D;
}

// Rows 0-2 constrain the current contact points, rows 3-5 the predicted
// ones; the predicted normal row also reduces the linearized next gap,
// erp * (gap + dgap). Each half is projected onto its own Coulomb cone.
constraint_factor_t make_extended_contact_factor(
  SceneSnapshot const& scene,
  contact_t const& contact,
  diffable_contact_feature_t const& feature,
  simulation_config_t const& config,
  Scalar dt) {
  BodyInstance const& body_1 =
    scene.body(contact.feature.pair.first.entity);
  BodyInstance const& body_2 =
    scene.body(contact.feature.pair.second.entity);
  Matrix3 const R_cf = contact.frame.frameFromContact().transpose();
  Scalar const erp = contact_error_reduction_ratio(
    config.contact, body_1.id(), body_2.id());
  elliptical_contact_patch_t patch;
  if (config.contact.extended_patch_cap) {
    patch = estimate_patch(scene, contact, config.contact);
  }
  elliptical_contact_patch_t const* cap =
    config.contact.extended_patch_cap ? &patch : nullptr;

  matrix_x6_t C_1(6, 6);
  matrix_x6_t C_2(6, 6);
  C_1.topRows<3>() =
    R_cf * point_velocity_jac(body_1, contact.feature.point_first);
  C_2.topRows<3>() =
    R_cf * point_velocity_jac(body_2, contact.feature.point_second);
  C_1.bottomRows<3>() = R_cf * next_point_jac(
    body_1, contact.feature.pair.first.geometry, contact,
    contact.feature.point_first, contact.frame.normal,
    feature.d_normal.leftCols<6>(), feature.d_point_first.leftCols<6>(), cap);
  C_2.bottomRows<3>() = R_cf * next_point_jac(
    body_2, contact.feature.pair.second.geometry, contact,
    contact.feature.point_second, -contact.frame.normal,
    -feature.d_normal.rightCols<6>(), feature.d_point_second.rightCols<6>(),
    cap);
  C_1.row(5) -= erp * feature.d_gap.leftCols<6>();
  C_2.row(5) += erp * feature.d_gap.rightCols<6>();

  vector_x_t error = vector_x_t::Zero(6);
  error[2] = erp * contact.feature.gap;
  error[5] = erp * contact.feature.gap;
  constraint_factor_t factor {
    .id = factor_id_t {
      .kind = factor_kind_e::contact_6d,
      .first = body_1.id(),
      .second = body_2.id(),
      .first_geometry = contact.feature.pair.first.geometry,
      .second_geometry = contact.feature.pair.second.geometry,
    },
    .hard_inequality = true,
    .entities = {},
    .jacobians = {},
    .error = std::move(error),
    .projector = [friction = contact.friction](vector_x_t const& v) {
      vector_x_t projected(6);
      projected << project_coulomb_impulse(v.head<3>(), friction),
        project_coulomb_impulse(v.tail<3>(), friction);
      return projected;
    },
    // Both halves are forces in the contact frame, which a single row basis
    // cannot express; the experiment keeps the raw warm start.
    .basis = {},
  };
  matrix_x6_t const J_1 = -dt * C_1;
  matrix_x6_t const J_2 = dt * C_2;
  if (body_1.isDynamic()) {
    factor.entities.push_back(body_1.id());
    factor.jacobians.push_back(J_1);
  } else {
    factor.error += J_1 * known_motion(body_1);
  }
  if (body_2.isDynamic()) {
    factor.entities.push_back(body_2.id());
    factor.jacobians.push_back(J_2);
  } else {
    factor.error += J_2 * known_motion(body_2);
  }
  return factor;
}

// Material point of a DSF that faces dir_next after the body turns by
// dt * angular: the support along R exp(-dt w) R' dir_next at the current
// pose, so it lies on the surface it will contact.
Vector3 predicted_support(
  BodyInstance const& body,
  GeometryId geometry,
  Vector3 const& dir_next,
  Vector3 const& angular,
  Scalar dt) {
  auto const& dsf =
    static_cast<DsfVertGeometry const&>(body.model().geometry(geometry));
  Vector3 const turn = -dt * angular;
  Scalar const angle = turn.norm();
  Matrix3 const R = body.frameFromBody().orientation.toRotationMatrix();
  Vector3 dir = dir_next;
  if (angle > 0.0) {
    dir = R * Eigen::AngleAxisd(angle, turn / angle) * R.transpose() *
      dir_next;
  }
  return dsf.support(dir, body.frameFromBody()).s;
}

// Rows 0-2 constrain the current contact points. Rows 3-5 constrain the
// material points that will be the contact points after the step, predicted
// with the lookahead velocity v: the normal moves by dt * dn/dq * v and each
// body turns by dt * w. A force there acts at a lever from the current point.
// A plane side uses its point below the other body's predicted point.
constraint_factor_t make_lookahead_contact_factor(
  SceneSnapshot const& scene,
  contact_t const& contact,
  diffable_contact_feature_t const& feature,
  std::map<EntityId, Vector6> const& lookahead,
  simulation_config_t const& config,
  Scalar dt) {
  BodyInstance const& body_1 =
    scene.body(contact.feature.pair.first.entity);
  BodyInstance const& body_2 =
    scene.body(contact.feature.pair.second.entity);
  Matrix3 const R_cf = contact.frame.frameFromContact().transpose();
  Vector3 const& normal = contact.frame.normal;
  Scalar const erp = contact_error_reduction_ratio(
    config.contact, body_1.id(), body_2.id());

  Vector6 const& motion_1 = lookahead.at(body_1.id());
  Vector6 const& motion_2 = lookahead.at(body_2.id());
  Eigen::Matrix<Scalar, 12, 1> motion;
  motion << motion_1, motion_2;
  Vector3 const normal_next =
    (normal + dt * feature.d_normal * motion).normalized();
  bool const dsf_1 = body_1.model().geometry(
    contact.feature.pair.first.geometry).type() == geometry_type_e::dsf_vert;
  bool const dsf_2 = body_2.model().geometry(
    contact.feature.pair.second.geometry).type() == geometry_type_e::dsf_vert;
  Vector3 point_1 = contact.feature.point_first;
  Vector3 point_2 = contact.feature.point_second;
  if (dsf_1) {
    point_1 = predicted_support(
      body_1, contact.feature.pair.first.geometry, normal_next,
      motion_1.tail<3>(), dt);
  }
  if (dsf_2) {
    point_2 = predicted_support(
      body_2, contact.feature.pair.second.geometry, -normal_next,
      motion_2.tail<3>(), dt);
  }
  Matrix3 const tangent = Matrix3::Identity() - normal * normal.transpose();
  if (!dsf_1) {
    point_1 += tangent * (point_2 - contact.feature.point_second);
  }
  if (!dsf_2) {
    point_2 += tangent * (point_1 - contact.feature.point_first);
  }

  matrix_x6_t C_1(6, 6);
  matrix_x6_t C_2(6, 6);
  C_1.topRows<3>() =
    R_cf * point_velocity_jac(body_1, contact.feature.point_first);
  C_2.topRows<3>() =
    R_cf * point_velocity_jac(body_2, contact.feature.point_second);
  C_1.bottomRows<3>() = R_cf * point_velocity_jac(body_1, point_1);
  C_2.bottomRows<3>() = R_cf * point_velocity_jac(body_2, point_2);

  vector_x_t error = vector_x_t::Zero(6);
  error[2] = erp * contact.feature.gap;
  error[5] = erp * normal.dot(point_2 - point_1);
  constraint_factor_t factor {
    .id = factor_id_t {
      .kind = factor_kind_e::contact_6d,
      .first = body_1.id(),
      .second = body_2.id(),
      .first_geometry = contact.feature.pair.first.geometry,
      .second_geometry = contact.feature.pair.second.geometry,
    },
    .hard_inequality = true,
    .entities = {},
    .jacobians = {},
    .error = std::move(error),
    .projector = [friction = contact.friction](vector_x_t const& v) {
      vector_x_t projected(6);
      projected << project_coulomb_impulse(v.head<3>(), friction),
        project_coulomb_impulse(v.tail<3>(), friction);
      return projected;
    },
    .basis = {},
  };
  matrix_x6_t const J_1 = -dt * C_1;
  matrix_x6_t const J_2 = dt * C_2;
  if (body_1.isDynamic()) {
    factor.entities.push_back(body_1.id());
    factor.jacobians.push_back(J_1);
  } else {
    factor.error += J_1 * known_motion(body_1);
  }
  if (body_2.isDynamic()) {
    factor.entities.push_back(body_2.id());
    factor.jacobians.push_back(J_2);
  } else {
    factor.error += J_2 * known_motion(body_2);
  }
  return factor;
}

}  // namespace

class Simulator::Impl {
public:
  explicit Impl(simulation_config_t config): config_(std::move(config)) {
    simulation_detail::validate_simulation_config(config_);
  }

  simulation_result_t step(SceneSnapshot const& scene, Scalar dt,
      std::map<EntityId, Vector3> const& external_forces = {}) {
    if (!std::isfinite(dt) || dt <= 0.0) {
      throw std::invalid_argument("simulation dt must be finite and positive");
    }

    for (auto const& [id, force] : external_forces)
      if (!scene.findBody(id) || !scene.body(id).isDynamic() || !force.allFinite())
        throw std::invalid_argument("external COM force requires a dynamic scene body and finite XYZ force");

    solver_.clear_factors();
    // The equations of motion are the objective of the constraint solve, so
    // they are handed to it as per-body dynamics rather than as factors.
    std::map<EntityId, constraint_node_t> nodes;
    Scalar total_mass = 0.0;
    int dynamic_count = 0;
    for (std::size_t i = 0; i < scene.bodyCount(); ++i) {
      BodyInstance const& body = scene.body(i);
      if (!body.isDynamic()) {
        continue;
      }
      if (!body.model().hasInertial()) {
        throw std::invalid_argument("dynamic body requires inertial data");
      }
      inertial_t const& inertial = body.model().inertial();
      total_mass += inertial.mass;
      ++dynamic_count;

      Matrix6 const M = mass_matrix(body);
      Eigen::LLT<Matrix6> const M_llt {M};
      if (M_llt.info() != Eigen::Success) {
        throw std::runtime_error("dynamic body mass matrix is not positive definite");
      }
      Vector6 const velocity = vectorized(body.motion());
      Vector3 force = inertial.mass * config_.gravity;
      if (auto it = external_forces.find(body.id()); it != external_forces.end())
        force += it->second;
      Scalar const linear = config_.linear_damping.value_or(config_.damping);
      Scalar const angular = config_.angular_damping.value_or(config_.damping);
      Matrix6 damped_M = (1.0 + dt * linear) * M;
      if (angular != linear) {
        Matrix3 const R = inertial.body_from_inertial.orientation.toRotationMatrix();
        damped_M.bottomRightCorner<3, 3>() +=
          dt * (angular - linear) * R * inertial.inertia * R.transpose();
      }
      nodes.emplace(body.id(), constraint_node_t {
        // Backward Euler: (M + dt D) v_next = p + impulse. D is assembled
        // in COM coordinates, preserving symmetry and offset-COM coupling.
        // Physical inertia and incoming momentum remain unchanged.
        .mass = damped_M,
        .momentum = M * velocity + com_force(body, force) * dt,
        .velocity = velocity,
      });
    }

    std::vector<EntityId> entities;
    entities.reserve(scene.bodyCount());
    for (std::size_t i = 0; i < scene.bodyCount(); ++i) {
      entities.push_back(scene.body(i).id());
    }
    std::shared_ptr<SceneSnapshot const> const scene_ref(
      &scene, [](SceneSnapshot const*) {});
    SceneView const view {scene_ref, std::move(entities)};
    std::vector<collision_body_pair_t> const body_pairs =
      bounding_volume_broad_phase(view, config_.contact.detection_margin);
    std::vector<collision_pair_t> const geom_pairs =
      bounding_volume_middle_phase(
        view, body_pairs, config_.contact.detection_margin);

    bool const extended = config_.contact.model ==
      simulation_contact_model_e::extended_6d;
    bool const lookahead = config_.contact.model ==
      simulation_contact_model_e::lookahead_6d;
    // Lookahead velocity: the incoming velocity, i.e. the previous step's
    // solution. Averaging two steps was tried and destabilized dt = 0.01.
    std::map<EntityId, Vector6> lookahead_motion;
    for (std::size_t i = 0; i < scene.bodyCount(); ++i) {
      lookahead_motion.emplace(scene.body(i).id(), known_motion(scene.body(i)));
    }
    std::vector<contact_t> contacts;
    for (collision_pair_t const& pair : geom_pairs) {
      BodyInstance const& body_1 = scene.body(pair.first.entity);
      BodyInstance const& body_2 = scene.body(pair.second.entity);
      if (!body_1.isDynamic() && !body_2.isDynamic()) {
        continue;
      }
      if ((extended || lookahead) && has_diffable_contact(scene, pair)) {
        diffable_contact_feature_t const feature =
          compute_diffable_contact(scene, pair);
        if (feature.gap > config_.contact.detection_margin) {
          continue;
        }
        contact_t contact = make_contact(scene, feature);
        solver_.add_factor(lookahead
          ? make_lookahead_contact_factor(
              scene, contact, feature, lookahead_motion, config_, dt)
          : make_extended_contact_factor(scene, contact, feature, config_, dt));
        contacts.push_back(std::move(contact));
        continue;
      }
      contact_feature_t feature = compute_contact(scene, pair);
      if (feature.gap > config_.contact.detection_margin) {
        continue;
      }
      contact_t contact = make_contact(scene, std::move(feature));
      solver_.add_factor(make_contact_factor(scene, contact, config_, dt));
      contacts.push_back(std::move(contact));
    }

    Scalar const dynamics_scale = dynamic_count > 0
      ? std::max(Scalar {1.0}, total_mass / dynamic_count)
      : Scalar {1.0};
    simulation_solver_stats_t const stats =
      solver_.solve(nodes, config_.solver, dynamics_scale);

    std::vector<BodyInstance> bodies;
    bodies.reserve(scene.bodyCount());
    for (std::size_t i = 0; i < scene.bodyCount(); ++i) {
      BodyInstance const& body = scene.body(i);
      motion_t motion = body.motion();
      if (body.isDynamic()) {
        motion = motion_from(nodes.at(body.id()).velocity);
      }
      pose_t pose = body.frameFromBody();
      if (body.isMovable()) {
        pose = integrate_pose(pose, motion, dt);
      }
      bodies.emplace_back(body_instance_config_t {
        .id = body.id(),
        .model = body.modelPtr(),
        .frame_from_body = std::move(pose),
        .motion = std::move(motion),
        .mobility = body.mobility(),
      });
    }
    auto snapshot = std::make_shared<SceneSnapshot>(scene_snapshot_config_t {
      .frame = scene.frame(),
      .bodies = std::move(bodies),
    });
    return simulation_result_t {
      .snapshot = std::move(snapshot),
      .contacts = std::move(contacts),
      .solver = stats,
    };
  }

  simulation_result_t step_n(
    SceneSnapshot const& scene, Scalar dt, std::size_t count) {
    if (count == 0) {
      return simulation_result_t {
        .snapshot = copy_snapshot(scene),
        .contacts = {},
        .solver = {},
      };
    }

    simulation_result_t result = step(scene, dt);
    for (std::size_t iter = 1; iter < count; ++iter) {
      result = step(*result.snapshot, dt);
    }
    return result;
  }

  simulation_config_t config_;
  simulation_detail::ConstraintSolver solver_;
};

Simulator::Simulator(simulation_config_t config)
    : impl_(std::make_unique<Impl>(std::move(config))) {
}

Simulator::~Simulator() = default;
Simulator::Simulator(Simulator&&) noexcept = default;
Simulator& Simulator::operator=(Simulator&&) noexcept = default;

simulation_config_t const& Simulator::config() const noexcept {
  return impl_->config_;
}

simulation_result_t Simulator::step(SceneSnapshot const& scene, Scalar dt,
    std::map<EntityId, Vector3> const& external_forces) {
  return impl_->step(scene, dt, external_forces);
}

simulation_result_t Simulator::step_n(
  SceneSnapshot const& scene, Scalar dt, std::size_t count) {
  return impl_->step_n(scene, dt, count);
}

void Simulator::clearWarmStart() {
  impl_->solver_.clear_warm_start();
}

}  // namespace stacking_core
