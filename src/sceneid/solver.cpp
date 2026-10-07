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
  Scalar const cutoff_sq = config.outlier_cutoff * config.outlier_cutoff;
  for (Eigen::Index j = 0; j < problem.observation.points.cols(); ++j) {
    Scalar best = std::numeric_limits<Scalar>::infinity();
    Scalar second = best;
    for (auto const& sample : samples) {
      Scalar const d = (sample.point - problem.observation.points.col(j))
                         .squaredNorm();
      if (d < best) {
        second = best;
        best = d;
      } else if (d < second) {
        second = d;
      }
    }
    Scalar const tol = 1e-12 * std::max({best, cutoff_sq, 1e-12});
    if (best <= cutoff_sq + tol &&
        (std::abs(best - cutoff_sq) <= tol ||
         std::abs(best - second) <= tol)) {
      return true;
    }
  }
  return false;
}

} // namespace

sceneid_icp_prox_result_t solve_sceneid_icp_proximal(
  sceneid_problem_t const& problem, sceneid_config_t const& config,
  std::span<pose_t const> chart_seed,
  std::span<pose_t const> physical_poses,
  std::span<Vector6 const> multiplier,
  std::span<Vector6 const> initial,
  sceneid_scan_evaluator_t const& scan) {
  std::size_t const count = problem.stones.size();
  if (chart_seed.size() != count || physical_poses.size() != count ||
      multiplier.size() != count ||
      initial.size() != count ||
      !std::isfinite(config.pose_length_scale) ||
      config.pose_length_scale <= 0.0 ||
      !std::isfinite(config.consensus_penalty) ||
      config.consensus_penalty <= 0.0 ||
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
    result.scan.loss, result.poses, physical_poses, multiplier, metric,
    config.consensus_penalty);
  Scalar radius = config.icp_trust_radius;

  std::unordered_map<EntityId, std::size_t> stone_index;
  for (std::size_t i = 0; i < count; ++i) {
    stone_index.emplace(problem.stones[i].entity, i);
  }
  for (std::size_t iter = 0; iter < config.icp_max_iterations; ++iter) {
    blocks_t hess(count, Matrix6::Zero());
    vectors_t grad(count, Vector6::Zero());
    for (std::size_t i = 0; i < count; ++i) {
      Vector6 const residual = sceneid_detail::consensus_residual(
        result.poses[i], physical_poses[i]);
      Matrix6 jac = Matrix6::Identity();
      jac.bottomRightCorner<3, 3>() =
        sceneid_detail::right_jacobian_inverse(residual.tail<3>()) *
        right_jacobian(result.coordinates[i].tail<3>());
      grad[i] = jac.transpose() *
        (multiplier[i] + config.consensus_penalty * metric * residual);
      hess[i] = config.consensus_penalty * jac.transpose() * metric * jac +
                1e-8 * Matrix6::Identity();
    }
    for (std::size_t j = 0; j < result.scan.matches.size(); ++j) {
      auto const& match = result.scan.matches[j];
      if (!match.entity.valid()) {
        continue;
      }
      std::size_t const i = stone_index.at(match.entity);
      auto const& surface = *problem.stones[i].surface;
      Vector3 const body_point = transform_point(
        surface.body_from_surface,
        surface.points_surface.col(static_cast<Eigen::Index>(match.sample_index)));
      Vector3 const scene_point = transform_point(result.poses[i], body_point);
      Vector3 const residual =
        (scene_point - problem.observation.points.col(static_cast<Eigen::Index>(j))) /
        config.scan_sigma;
      Scalar const norm = residual.norm();
      Scalar const weight = norm <= config.huber_delta || norm == 0.0 ?
        1.0 : config.huber_delta / norm;
      Matrix36 jac;
      jac.leftCols<3>() = Matrix3::Identity() / config.scan_sigma;
      jac.rightCols<3>() =
        -result.poses[i].orientation.toRotationMatrix() * skew(body_point) *
        right_jacobian(result.coordinates[i].tail<3>()) /
        config.scan_sigma;
      Scalar const scale = weight / config.reference_scan_points;
      grad[i] += scale * jac.transpose() * residual;
      hess[i] += scale * jac.transpose() * jac;
    }
    Scalar squared = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
      squared += grad[i].dot(metric.inverse() * grad[i]);
    }
    result.stationarity = std::sqrt(std::max(0.0, squared));
    result.iterations = iter;
    sceneid_detail::progress_log(config, "icp", "iteration=", iter + 1,
      "/", config.icp_max_iterations, " scan_loss=", result.scan.loss,
      " objective=", result.objective, " stationarity=", result.stationarity,
      " radius=", radius, " accepted_steps=", result.accepted_steps);
    if (!std::isfinite(result.stationarity)) {
      result.status = sceneid_icp_status_e::numerical_failure;
      return result;
    }
    if (result.stationarity <= config.icp_stationarity_tolerance) {
      result.ambiguous_matches = has_ambiguous_match(
        problem, config, result.poses);
      result.status = result.ambiguous_matches ?
        sceneid_icp_status_e::stagnated : sceneid_icp_status_e::converged;
      return result;
    }
    vectors_t step(count, Vector6::Zero());
    bool accepted = false;
    for (int trial = 0; trial < 20; ++trial) {
      if (!solve_step(hess, grad, metric, radius, step)) {
        result.status = sceneid_icp_status_e::numerical_failure;
        return result;
      }
      result.step_norm = metric_norm(step, metric);
      vectors_t candidate = result.coordinates;
      for (std::size_t i = 0; i < count; ++i) {
        candidate[i] += step[i];
      }
      bool chart_valid = true;
      for (auto const& value : candidate) {
        chart_valid &= value.tail<3>().norm() < 1.5;
      }
      if (chart_valid) {
        auto poses = chart_poses(chart_seed, candidate);
        auto candidate_scan = scan(poses);
        Scalar const objective = proximal_cost(
          candidate_scan.loss, poses, physical_poses, multiplier, metric,
          config.consensus_penalty);
        if (std::isfinite(objective) &&
            objective < result.objective -
              1e-12 * std::max(1.0, std::abs(result.objective))) {
          result.coordinates = std::move(candidate);
          result.poses = std::move(poses);
          result.scan = std::move(candidate_scan);
          result.objective = objective;
          ++result.accepted_steps;
          accepted = true;
          radius = std::min(config.icp_trust_radius, radius * 1.5);
          break;
        }
      }
      radius *= 0.5;
      if (radius < 1e-7) {
        break;
      }
    }
    result.iterations = iter + 1;
    if (!accepted) {
      result.status = sceneid_icp_status_e::stagnated;
      return result;
    }
  }
  result.status = sceneid_icp_status_e::iteration_limit;
  return result;
}

sceneid_icp_prox_result_t solve_sceneid_icp_proximal(
  sceneid_problem_t const& problem, sceneid_config_t const& config,
  std::span<pose_t const> chart_seed,
  std::span<pose_t const> physical_poses,
  std::span<Vector6 const> multiplier,
  std::span<Vector6 const> initial) {
  return solve_sceneid_icp_proximal(
    problem, config, chart_seed, physical_poses, multiplier, initial,
    [&](std::span<pose_t const> poses) {
      return evaluate_sceneid_scan(problem, config, poses);
    });
}

} // namespace stacking_core
