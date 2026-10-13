#include <stacking_core/contact/limit_surface_6d.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace stacking_core {
namespace {

// Euclidean projection of moment onto the ellipse
//   (moment[0] / limit[0])^2 + (moment[1] / limit[1])^2 <= 1.
// The projection is limit^2 * moment / (limit^2 + kappa), where kappa >= 0
// solves h(kappa) = 1 for h = F^(-1/2), F = sum w / (limit^2 + kappa)^2 and
// w = (limit * moment)^2. h is linear in kappa for a circle and nearly so for
// an ellipse. No single term may exceed one at the root, which bounds kappa
// within a factor of about sqrt(2); safeguarded Newton from that lower bound
// takes a few iterations. Stopping on kappa relative to kappa + min(limit^2)
// bounds the relative error of the projected moment.
Eigen::Vector2d project_moment(
  Eigen::Vector2d const& moment,
  Eigen::Vector2d const& limit,
  limit_surface_projection_config_t const& config) {
  if (limit[0] == 0.0 || limit[1] == 0.0) {
    return moment.cwiseMax(-limit).cwiseMin(limit);
  }
  if (moment.cwiseQuotient(limit).squaredNorm() <= 1.0) {
    return moment;
  }

  Eigen::Vector2d const limit_sq = limit.cwiseAbs2();
  Eigen::Vector2d const weight = limit_sq.cwiseProduct(moment.cwiseAbs2());
  Scalar lower = std::max({
    Scalar {0.0},
    limit[0] * std::abs(moment[0]) - limit_sq[0],
    limit[1] * std::abs(moment[1]) - limit_sq[1]});
  Scalar upper =
    std::max(lower, std::sqrt(weight.sum()) - limit_sq.minCoeff());
  Scalar kappa = lower;
  for (int iter = 0; iter < config.max_iters; ++iter) {
    Scalar const inv_0 = 1.0 / (limit_sq[0] + kappa);
    Scalar const inv_1 = 1.0 / (limit_sq[1] + kappa);
    Scalar const sum_2 =
      weight[0] * inv_0 * inv_0 + weight[1] * inv_1 * inv_1;
    Scalar const sum_3 =
      weight[0] * inv_0 * inv_0 * inv_0 + weight[1] * inv_1 * inv_1 * inv_1;
    Scalar const h = 1.0 / std::sqrt(sum_2);
    if (h < 1.0) {
      lower = kappa;
    } else {
      upper = kappa;
    }

    Scalar next = 0.5 * (lower + upper);
    Scalar const newton = kappa - (h - 1.0) / (h * h * h * sum_3);
    if (std::isfinite(newton) && newton > lower && newton < upper) {
      next = newton;
    }
    bool const converged =
      std::abs(next - kappa) <= config.tol * (kappa + limit_sq.minCoeff());
    kappa = next;
    if (converged) {
      break;
    }
  }
  return Eigen::Vector2d {
    limit_sq[0] * moment[0] / (limit_sq[0] + kappa),
    limit_sq[1] * moment[1] / (limit_sq[1] + kappa)};
}

}  // namespace

Vector6 project_limit_surface_6d_impulse(
  Vector6 const& impulse_contact,
  Scalar friction,
  Scalar torsional_friction,
  elliptical_contact_patch_t const& patch,
  limit_surface_projection_config_t const& config) {
  if (!impulse_contact.allFinite()) {
    throw std::invalid_argument("contact impulse must be finite");
  }
  if (!std::isfinite(patch.semi_axis_first) || patch.semi_axis_first < 0.0 ||
      !std::isfinite(patch.semi_axis_second) || patch.semi_axis_second < 0.0) {
    throw std::invalid_argument(
      "contact patch semi-axis must be finite and non-negative");
  }

  Vector6 result = Vector6::Zero();
  result.head<4>() = project_limit_surface_impulse(
    impulse_contact.head<4>(), friction, torsional_friction, config);
  Scalar const normal = impulse_contact[2];
  if (normal <= 0.0) {
    return result;
  }
  // A moment about axis_first shifts the center of pressure along
  // axis_second, so it is bounded by semi_axis_second, and vice versa.
  Eigen::Vector2d const limit =
    normal * Eigen::Vector2d {patch.semi_axis_second, patch.semi_axis_first};
  result.tail<2>() =
    project_moment(impulse_contact.tail<2>(), limit, config);
  return result;
}

}  // namespace stacking_core
