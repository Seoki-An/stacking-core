#pragma once

#include <stacking_core/transform.hpp>

#include <span>
#include <vector>

namespace stacking_core::sceneid_detail {

[[nodiscard]] Matrix6 pose_metric(Scalar length);
[[nodiscard]] Matrix3 right_jacobian(Vector3 const& phi);
[[nodiscard]] Matrix3 right_jacobian_inverse(Vector3 const& phi);
[[nodiscard]] std::vector<pose_t> chart_poses(
  std::span<pose_t const> seed, std::span<Vector6 const> coords);
[[nodiscard]] Scalar metric_norm(
  std::span<Vector6 const> values, Matrix6 const& metric);
// Translation is in the scene frame; rotation is left-trivialized at z.
[[nodiscard]] Vector6 consensus_residual(pose_t const& x, pose_t const& z);
[[nodiscard]] Scalar consensus_cost(
  pose_t const& x, pose_t const& z, Vector6 const& multiplier,
  Matrix6 const& metric, Scalar rho);
// Pull the multiplier and quadratic penalty into the right tangent at x.
[[nodiscard]] Vector6 consensus_x_covector(
  pose_t const& x, pose_t const& z, Vector6 const& multiplier,
  Matrix6 const& metric, Scalar rho);
// The same covector pulled into the right tangent at z.
[[nodiscard]] Vector6 consensus_z_covector(
  pose_t const& x, pose_t const& z, Vector6 const& multiplier,
  Matrix6 const& metric, Scalar rho);

} // namespace stacking_core::sceneid_detail
