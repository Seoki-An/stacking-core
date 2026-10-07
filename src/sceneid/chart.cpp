#include "chart.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace stacking_core::sceneid_detail {
namespace {

Quaternion rotation_exp(Vector3 const& phi) {
  Scalar const angle = phi.norm();
  if (angle < 1e-8) {
    return normalized(Quaternion {1.0, 0.5 * phi.x(),
                                  0.5 * phi.y(), 0.5 * phi.z()});
  }
  return Quaternion {Eigen::AngleAxisd {angle, phi / angle}};
}

} // namespace

Matrix6 pose_metric(Scalar length) {
  Matrix6 metric = Matrix6::Identity();
  metric.topLeftCorner<3, 3>() *= 1.0 / (length * length);
  return metric;
}

Matrix3 right_jacobian(Vector3 const& phi) {
  Scalar const angle = phi.norm();
  Matrix3 const cross = skew(phi);
  if (angle < 1e-5) {
    return Matrix3::Identity() - 0.5 * cross + cross * cross / 6.0;
  }
  return Matrix3::Identity() -
    (1.0 - std::cos(angle)) / (angle * angle) * cross +
    (angle - std::sin(angle)) / (angle * angle * angle) * cross * cross;
}

Matrix3 right_jacobian_inverse(Vector3 const& phi) {
  Scalar const angle = phi.norm();
  Matrix3 const cross = skew(phi);
  if (angle < 1e-5) {
    return Matrix3::Identity() + 0.5 * cross + cross * cross / 12.0;
  }
  Scalar const half = 0.5 * angle;
  Scalar const scale =
    1.0 / (angle * angle) - std::cos(half) /
      (2.0 * angle * std::sin(half));
  return Matrix3::Identity() + 0.5 * cross + scale * cross * cross;
}

Vector6 consensus_residual(pose_t const& x, pose_t const& z) {
  Quaternion relative = normalized(z.orientation.conjugate() * x.orientation);
  if (relative.w() < 0.0) relative.coeffs() *= -1.0;
  Vector3 const imaginary = relative.vec();
  Scalar const norm = imaginary.norm();
  Scalar const angle = 2.0 * std::atan2(norm, relative.w());
  if (angle >= std::numbers::pi_v<Scalar> - 1e-6) {
    throw std::runtime_error("sceneid consensus crossed the rotation log cut");
  }
  Vector6 residual;
  residual.head<3>() = x.position - z.position;
  residual.tail<3>() = norm < 1e-8 ?
    2.0 * imaginary : angle / norm * imaginary;
  return residual;
}

Scalar consensus_cost(
  pose_t const& x, pose_t const& z, Vector6 const& multiplier,
  Matrix6 const& metric, Scalar rho) {
  Vector6 const residual = consensus_residual(x, z);
  return multiplier.dot(residual) +
    0.5 * rho * residual.dot(metric * residual);
}

Vector6 consensus_x_covector(
  pose_t const& x, pose_t const& z, Vector6 const& multiplier,
  Matrix6 const& metric, Scalar rho) {
  Vector6 const residual = consensus_residual(x, z);
  Vector6 const covector = multiplier + rho * metric * residual;
  Vector6 out;
  out.head<3>() = covector.head<3>();
  out.tail<3>() = right_jacobian_inverse(residual.tail<3>())
                    .transpose() * covector.tail<3>();
  return out;
}

Vector6 consensus_z_covector(
  pose_t const& x, pose_t const& z, Vector6 const& multiplier,
  Matrix6 const& metric, Scalar rho) {
  Vector6 const residual = consensus_residual(x, z);
  Vector6 const covector = multiplier + rho * metric * residual;
  Vector6 out;
  out.head<3>() = -covector.head<3>();
  out.tail<3>() = -right_jacobian_inverse(residual.tail<3>()) *
                  covector.tail<3>();
  return out;
}

std::vector<pose_t> chart_poses(
  std::span<pose_t const> seed, std::span<Vector6 const> coords) {
  std::vector<pose_t> poses;
  poses.reserve(seed.size());
  for (std::size_t i = 0; i < seed.size(); ++i) {
    poses.emplace_back(
      seed[i].position + coords[i].head<3>(),
      seed[i].orientation * rotation_exp(coords[i].tail<3>()));
  }
  return poses;
}

Scalar metric_norm(std::span<Vector6 const> values, Matrix6 const& metric) {
  Scalar squared = 0.0;
  for (Vector6 const& value : values) {
    squared += value.dot(metric * value);
  }
  return std::sqrt(std::max(0.0, squared));
}

} // namespace stacking_core::sceneid_detail
