#include <stacking_core/sceneid/solver.hpp>

#include <stacking_core/sceneid/evaluation.hpp>

#include "scan.hpp"
#include "chart.hpp"
#include "progress.hpp"

#include <Eigen/Cholesky>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stacking_core {
namespace {

using blocks_t = std::vector<Matrix6>;
using vectors_t = std::vector<Vector6>;
using sceneid_detail::chart_poses;
using sceneid_detail::metric_norm;
using sceneid_detail::pose_metric;
using sceneid_detail::right_jacobian;

Scalar proximal_cost(
  Scalar scan_loss, std::span<pose_t const> poses,
  std::span<pose_t const> physical_poses,
  std::span<Vector6 const> multiplier, Matrix6 const& metric, Scalar rho) {
  Scalar value = scan_loss;
  for (std::size_t i = 0; i < poses.size(); ++i) {
    value += sceneid_detail::consensus_cost(
      poses[i], physical_poses[i], multiplier[i], metric, rho);
  }
  return value;
}


bool solve_step(
  blocks_t const& hess, vectors_t const& grad, Matrix6 const& metric,
  Scalar radius, vectors_t& step) {
  auto solve_with_lambda = [&](Scalar lambda) {
    for (std::size_t i = 0; i < grad.size(); ++i) {
      Eigen::LDLT<Matrix6> factor(hess[i] + lambda * metric);
      if (factor.info() != Eigen::Success) {
        return false;
      }
      step[i] = factor.solve(-grad[i]);
      if (factor.info() != Eigen::Success || !step[i].allFinite()) {
        return false;
      }
    }
    return true;
  };
  if (!solve_with_lambda(0.0)) {
    return false;
  }
  if (metric_norm(step, metric) <= radius) {
    return true;
  }
  Scalar lower = 0.0;
  Scalar upper = 1.0;
  for (int i = 0; i < 80; ++i) {
    if (!solve_with_lambda(upper)) {
      return false;
    }
    if (metric_norm(step, metric) <= radius) {
      break;
    }
    lower = upper;
    upper *= 2.0;
    if (!std::isfinite(upper)) {
      return false;
    }
  }
  for (int i = 0; i < 48; ++i) {
    Scalar const mid = 0.5 * (lower + upper);
    if (!solve_with_lambda(mid)) {
      return false;
    }
    if (metric_norm(step, metric) > radius) {
      lower = mid;
    } else {
      upper = mid;
    }
  }
  return solve_with_lambda(upper);
}

bool has_ambiguous_match(
  sceneid_problem_t const& problem, sceneid_config_t const& config,
  std::span<pose_t const> poses) {
  auto const samples = sceneid_detail::prepare_samples(problem, poses);
  sceneid_detail::SampleGrid const grid(samples, config.outlier_cutoff);
  Scalar const cutoff_sq = config.outlier_cutoff * config.outlier_cutoff;
  for (Eigen::Index j = 0; j < problem.observation.points.cols(); ++j) {
    Vector3 const point = problem.observation.points.col(j);
    Scalar best = std::numeric_limits<Scalar>::infinity();
    Scalar second = best;
    // A tie matters only within the cutoff, where the grid is exact. Cells
    // beyond the current second distance cannot change either distance.
    auto const bound = [&] { return std::min(second, cutoff_sq); };
    grid.visit(point, bound, [&](std::size_t i) {
      Scalar const d = (samples[i].point - point).squaredNorm();
      if (d < best) {
        second = best;
        best = d;
      } else if (d < second) {
        second = d;
      }
    });
    if (std::isinf(best)) continue;
    Scalar const tol = 1e-12 * std::max({best, cutoff_sq, 1e-12});
    if (best <= cutoff_sq + tol &&
        (std::abs(best - cutoff_sq) <= tol ||
         std::abs(best - second) <= tol)) {
      return true;
    }
  }
  return false;
}

// One inlier of a frozen correspondence set. Outliers keep their fixed cost,
// so the frozen scan cost majorizes the scan loss and equals it where the
// correspondences were found.
struct frozen_match_t {
  std::size_t stone;
  Vector3 body_point;
  Vector3 observed;
};

std::vector<frozen_match_t> freeze(
  sceneid_problem_t const& problem, sceneid_scan_evaluation_t const& scan,
  std::unordered_map<EntityId, std::size_t> const& stone_index) {
  std::vector<frozen_match_t> out;
  for (std::size_t j = 0; j < scan.matches.size(); ++j) {
    auto const& match = scan.matches[j];
    if (!match.entity.valid()) continue;
    std::size_t const i = stone_index.at(match.entity);
    auto const& surface = *problem.stones[i].surface;
    out.push_back(frozen_match_t {
      .stone = i,
      .body_point = transform_point(
        surface.body_from_surface,
        surface.points_surface.col(static_cast<Eigen::Index>(match.sample_index))),
      .observed = problem.observation.points.col(static_cast<Eigen::Index>(j)),
    });
  }
  return out;
}

bool same_assignment(sceneid_scan_evaluation_t const& a,
                     sceneid_scan_evaluation_t const& b) {
  for (std::size_t j = 0; j < a.matches.size(); ++j) {
    if (a.matches[j].entity != b.matches[j].entity ||
        a.matches[j].sample_index != b.matches[j].sample_index) {
      return false;
    }
  }
  return true;
}

// h(|b|) - h(|a|) through |b|^2 - |a|^2 = (b + a).(b - a), which keeps the
// small cost changes near the optimum above the rounding of the totals.
Scalar huber_change(Vector3 const& a, Vector3 const& b, Scalar delta) {
  Scalar const na = a.norm();
  Scalar const nb = b.norm();
  Scalar const squares = (b + a).dot(b - a);
  if (na <= delta && nb <= delta) return 0.5 * squares;
  if (na > delta && nb > delta) return delta * squares / (na + nb);
  return sceneid_detail::huber(nb, delta) - sceneid_detail::huber(na, delta);
}

// Change of the frozen proximal objective between two pose sets.
Scalar frozen_change(
  sceneid_config_t const& config, std::span<frozen_match_t const> frozen,
  std::span<pose_t const> from, std::span<pose_t const> to,
  std::span<pose_t const> physical_poses,
  std::span<Vector6 const> multiplier, Scalar rho, Matrix6 const& metric) {
  Scalar scan = 0.0;
  for (frozen_match_t const& match : frozen) {
    Vector3 const a = transform_point(from[match.stone], match.body_point);
    Vector3 const b = transform_point(to[match.stone], match.body_point);
    Vector3 const residual = (a - match.observed) / config.scan_sigma;
    scan += huber_change(
      residual, residual + (b - a) / config.scan_sigma, config.huber_delta);
  }
  Scalar change = scan / config.reference_scan_points;
  for (std::size_t i = 0; i < from.size(); ++i) {
    Vector6 const a = sceneid_detail::consensus_residual(
      from[i], physical_poses[i]);
    Vector6 const b = sceneid_detail::consensus_residual(
      to[i], physical_poses[i]);
    change += multiplier[i].dot(b - a) +
      0.5 * rho * (b + a).dot(metric * (b - a));
  }
  return change;
}

// Gauss-Newton model of the frozen proximal objective at the coordinates.
void assemble(
  sceneid_config_t const& config, std::span<frozen_match_t const> frozen,
  std::span<Vector6 const> coordinates, std::span<pose_t const> poses,
  std::span<pose_t const> physical_poses,
  std::span<Vector6 const> multiplier, Scalar rho, Matrix6 const& metric,
  blocks_t& hess, vectors_t& grad) {
  std::size_t const count = poses.size();
  hess.assign(count, Matrix6::Zero());
  grad.assign(count, Vector6::Zero());
  for (std::size_t i = 0; i < count; ++i) {
    Vector6 const residual = sceneid_detail::consensus_residual(
      poses[i], physical_poses[i]);
    Matrix6 jac = Matrix6::Identity();
    jac.bottomRightCorner<3, 3>() =
      sceneid_detail::right_jacobian_inverse(residual.tail<3>()) *
      right_jacobian(coordinates[i].tail<3>());
    grad[i] = jac.transpose() *
      (multiplier[i] + rho * metric * residual);
    hess[i] = rho * jac.transpose() * metric * jac +
              1e-8 * Matrix6::Identity();
  }
  for (frozen_match_t const& match : frozen) {
    std::size_t const i = match.stone;
    Vector3 const residual =
      (transform_point(poses[i], match.body_point) - match.observed) /
      config.scan_sigma;
    Scalar const norm = residual.norm();
    Scalar const weight = norm <= config.huber_delta || norm == 0.0 ?
      1.0 : config.huber_delta / norm;
    Matrix36 jac;
    jac.leftCols<3>() = Matrix3::Identity() / config.scan_sigma;
    jac.rightCols<3>() =
      -poses[i].orientation.toRotationMatrix() * skew(match.body_point) *
      right_jacobian(coordinates[i].tail<3>()) / config.scan_sigma;
    Scalar const scale = weight / config.reference_scan_points;
    grad[i] += scale * jac.transpose() * residual;
    hess[i] += scale * jac.transpose() * jac;
  }
}

} // namespace

sceneid_icp_prox_result_t solve_sceneid_icp_proximal(
  sceneid_problem_t const& problem, sceneid_config_t const& config,
  std::span<pose_t const> chart_seed,
  std::span<pose_t const> physical_poses,
  std::span<Vector6 const> multiplier,
  Scalar rho,
  std::span<Vector6 const> initial,
  sceneid_scan_evaluator_t const& scan) {
  std::size_t const count = problem.stones.size();
  if (chart_seed.size() != count || physical_poses.size() != count ||
      multiplier.size() != count ||
      initial.size() != count ||
      !std::isfinite(config.pose_length_scale) ||
      config.pose_length_scale <= 0.0 ||
      !std::isfinite(rho) || rho <= 0.0 ||
      !std::isfinite(config.icp_trust_radius) ||
      config.icp_trust_radius <= 0.0 ||
      !std::isfinite(config.icp_stationarity_tolerance) ||
      config.icp_stationarity_tolerance <= 0.0 ||
      config.icp_max_iterations == 0) {
    throw std::invalid_argument("sceneid ICP proximal inputs are invalid");
  }
  for (std::size_t i = 0; i < count; ++i) {
    if (!is_valid(chart_seed[i]) || !is_valid(physical_poses[i]) ||
        !multiplier[i].allFinite() ||
        !initial[i].allFinite() ||
        initial[i].tail<3>().norm() >= 1.5) {
      throw std::invalid_argument("sceneid ICP chart is invalid or too wide");
    }
  }
  (void) sceneid_detail::validate_and_resolve_poses(problem, config, chart_seed);
  Matrix6 const metric = pose_metric(config.pose_length_scale);
  sceneid_icp_prox_result_t result;
  sceneid_detail::progress_scope_t progress(config, "icp", result);
  result.coordinates.assign(initial.begin(), initial.end());
  result.poses = chart_poses(chart_seed, result.coordinates);
  result.scan = scan(result.poses);
  result.objective = proximal_cost(
    result.scan.loss, result.poses, physical_poses, multiplier, metric, rho);
  std::unordered_map<EntityId, std::size_t> stone_index;
  for (std::size_t i = 0; i < count; ++i) {
    stone_index.emplace(problem.stones[i].entity, i);
  }

  // Correspondences are frozen for a trust-region solve of the resulting
  // smooth objective, whose costs are compared only with each other. Matching
  // again cannot increase the scan loss, and an unchanged assignment at a
  // stationary point ends the solve.
  Scalar radius = config.icp_trust_radius;
  blocks_t hess;
  vectors_t grad;
  while (true) {
    auto const frozen = freeze(problem, result.scan, stone_index);
    bool stationary = false;
    while (true) {
      assemble(config, frozen, result.coordinates, result.poses,
               physical_poses, multiplier, rho, metric, hess, grad);
      Scalar squared = 0.0;
      for (std::size_t i = 0; i < count; ++i) {
        squared += grad[i].dot(metric.inverse() * grad[i]);
      }
      result.stationarity = std::sqrt(std::max(0.0, squared));
      sceneid_detail::progress_log(config, "icp", "iteration=",
        result.iterations + 1, "/", config.icp_max_iterations,
        " matches=", frozen.size(), " stationarity=", result.stationarity,
        " radius=", radius, " accepted_steps=", result.accepted_steps);
      if (!std::isfinite(result.stationarity)) {
        result.status = sceneid_icp_status_e::numerical_failure;
        return result;
      }
      if (result.stationarity <= config.icp_stationarity_tolerance) {
        stationary = true;
        break;
      }
      if (result.iterations == config.icp_max_iterations || radius < 1e-7) {
        break;
      }
      ++result.iterations;
      vectors_t step(count, Vector6::Zero());
      if (!solve_step(hess, grad, metric, radius, step)) {
        result.status = sceneid_icp_status_e::numerical_failure;
        return result;
      }
      result.step_norm = metric_norm(step, metric);
      Scalar predicted = 0.0;
      vectors_t candidate = result.coordinates;
      bool chart_valid = true;
      for (std::size_t i = 0; i < count; ++i) {
        predicted -= grad[i].dot(step[i]) + 0.5 * step[i].dot(hess[i] * step[i]);
        candidate[i] += step[i];
        chart_valid &= candidate[i].tail<3>().norm() < 1.5;
      }
      if (chart_valid) {
        auto poses = chart_poses(chart_seed, candidate);
        Scalar const change = frozen_change(
          config, frozen, result.poses, poses, physical_poses, multiplier,
          rho, metric);
        if (std::isfinite(change) && change < 0.0) {
          result.coordinates = std::move(candidate);
          result.poses = std::move(poses);
          ++result.accepted_steps;
          if (-change >= 0.75 * predicted) {
            radius = std::min(config.icp_trust_radius, radius * 1.5);
          }
          continue;
        }
      }
      radius = 0.5 * std::min(radius, result.step_norm);
    }

    auto rescan = scan(result.poses);
    bool const fixed = same_assignment(result.scan, rescan);
    result.scan = std::move(rescan);
    result.objective = proximal_cost(
      result.scan.loss, result.poses, physical_poses, multiplier, metric, rho);
    if (!fixed && result.iterations < config.icp_max_iterations) {
      continue;
    }
    if (!fixed) {
      result.status = sceneid_icp_status_e::iteration_limit;
    } else if (!stationary) {
      result.status = result.iterations == config.icp_max_iterations ?
        sceneid_icp_status_e::iteration_limit : sceneid_icp_status_e::stagnated;
    } else {
      result.ambiguous_matches = has_ambiguous_match(
        problem, config, result.poses);
      result.status = result.ambiguous_matches ?
        sceneid_icp_status_e::stagnated : sceneid_icp_status_e::converged;
    }
    return result;
  }
}

sceneid_icp_prox_result_t solve_sceneid_icp_proximal(
  sceneid_problem_t const& problem, sceneid_config_t const& config,
  std::span<pose_t const> chart_seed,
  std::span<pose_t const> physical_poses,
  std::span<Vector6 const> multiplier,
  Scalar rho,
  std::span<Vector6 const> initial) {
  return solve_sceneid_icp_proximal(
    problem, config, chart_seed, physical_poses, multiplier, rho, initial,
    [&](std::span<pose_t const> poses) {
      return evaluate_sceneid_scan(problem, config, poses);
    });
}

} // namespace stacking_core
