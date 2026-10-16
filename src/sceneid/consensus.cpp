#include <stacking_core/sceneid/solver.hpp>

#include <stacking_core/sceneid/evaluation.hpp>
#include <stacking_core/sceneid/physical.hpp>

#include "chart.hpp"
#include "progress.hpp"
#include "evidence.hpp"
#include "scan.hpp"
#include "scene_state.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace stacking_core {
namespace {

using vectors_t = std::vector<Vector6>;

bool positive(Scalar value) {
  return std::isfinite(value) && value > 0.0;
}

bool valid_outer_config(sceneid_config_t const& config) {
  return config.consensus_max_iterations > 0 &&
    positive(config.pose_length_scale) &&
    positive(config.consensus_primal_tolerance) &&
    positive(config.consensus_dual_tolerance) &&
    config.min_placed_inliers > 0 &&
    std::isfinite(config.min_placed_information) &&
    config.min_placed_information >= 0.0 &&
    positive(config.max_placed_rmse_sigma) &&
    positive(config.max_mean_scan_cost) &&
    positive(config.occluded_translation_sigma) &&
    positive(config.occluded_rotation_sigma);
}

sceneid_status_e icp_failure(sceneid_icp_status_e status) {
  switch (status) {
  case sceneid_icp_status_e::stagnated:
    return sceneid_status_e::icp_stagnated;
  case sceneid_icp_status_e::iteration_limit:
    return sceneid_status_e::iteration_limit;
  case sceneid_icp_status_e::numerical_failure:
    return sceneid_status_e::numerical_failure;
  case sceneid_icp_status_e::converged:
    break;
  }
  return sceneid_status_e::numerical_failure;
}

sceneid_status_e physical_failure(sceneid_physical_status_e status) {
  switch (status) {
  case sceneid_physical_status_e::infeasible:
    return sceneid_status_e::physically_infeasible;
  case sceneid_physical_status_e::stagnated:
    return sceneid_status_e::physical_stagnated;
  case sceneid_physical_status_e::iteration_limit:
    return sceneid_status_e::iteration_limit;
  case sceneid_physical_status_e::force_failure:
  case sceneid_physical_status_e::numerical_failure:
    return sceneid_status_e::numerical_failure;
  case sceneid_physical_status_e::converged:
    break;
  }
  return sceneid_status_e::numerical_failure;
}

void update_proposal(
  sceneid_result_t& result, sceneid_problem_t const& problem,
  sceneid_config_t const& config, std::vector<bool> const& occluded,
  std::span<pose_t const> poses, sceneid_scan_evaluator_t const& scan) {
  result.proposed_poses.assign(poses.begin(), poses.end());
  result.proposed_scan = scan(result.proposed_poses);
  result.gap_screen = screen_sceneid_gaps(
    problem, config, result.proposed_poses);
  result.evidence = sceneid_detail::evaluate_sceneid_evidence(
    problem, config, result.proposed_poses, result.proposed_scan);
  for (std::size_t i = 0; i < result.evidence.size(); ++i) {
    result.evidence[i].occluded = occluded[i];
  }
  for (auto const& evidence : result.evidence) {
    if (evidence.entity == problem.placed) {
      result.placed_evidence = evidence;
      break;
    }
  }
}

// Average prior stiffness per pose coordinate in the pose metric's scaled
// coordinates.
Scalar prior_stiffness(
  sceneid_config_t const& config, sceneid_stone_t const& stone) {
  Scalar const length = config.pose_length_scale;
  Scalar const sigma_t = sceneid_detail::translation_sigma(config, stone);
  Scalar const sigma_r = sceneid_detail::rotation_sigma(config, stone);
  return (3.0 * length * length / (sigma_t * sigma_t) +
          3.0 / (sigma_r * sigma_r)) / 6.0;
}

// A stone the scan constrains less than its prior at the seed carries the
// occluded prior scales, unless it sets its own.
std::vector<bool> resolve_occluded_priors(
  sceneid_problem_t& problem, sceneid_config_t const& config,
  std::span<Matrix6 const> information) {
  std::vector<bool> occluded(problem.stones.size());
  for (std::size_t i = 0; i < problem.stones.size(); ++i) {
    sceneid_stone_t& stone = problem.stones[i];
    occluded[i] = information[i].trace() / 6.0 < prior_stiffness(config, stone);
    if (occluded[i]) {
      stone.translation_sigma = stone.translation_sigma.value_or(
        config.occluded_translation_sigma);
      stone.rotation_sigma = stone.rotation_sigma.value_or(
        config.occluded_rotation_sigma);
    }
  }
  return occluded;
}

// The penalty balances the two blocks it couples: the geometric mean of the
// average scan and prior stiffness per stone, both in the pose metric's scaled
// coordinates. Without scan evidence only the prior is stiff.
Scalar consensus_penalty(
  sceneid_problem_t const& problem, sceneid_config_t const& config,
  std::span<Matrix6 const> information) {
  Scalar scan_stiffness = 0.0;
  Scalar prior = 0.0;
  for (std::size_t i = 0; i < problem.stones.size(); ++i) {
    scan_stiffness += information[i].trace() / 6.0;
    prior += prior_stiffness(config, problem.stones[i]);
  }
  Scalar const count = static_cast<Scalar>(problem.stones.size());
  scan_stiffness /= count;
  prior /= count;
  return scan_stiffness > 0.0 ? std::sqrt(scan_stiffness * prior) : prior;
}

Scalar dual_norm(
  std::span<pose_t const> x, std::span<pose_t const> current,
  std::span<pose_t const> previous,
  std::span<Vector6 const> multiplier,
  std::span<Vector6 const> next_multiplier,
  Matrix6 const& metric, Scalar rho) {
  Scalar squared = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    // Difference between the x-block's augmented covector and the new
    // Lagrangian covector, both pulled into the same tangent at x.
    Vector6 const value = sceneid_detail::consensus_x_covector(
      x[i], current[i], next_multiplier[i], metric, 0.0) -
      sceneid_detail::consensus_x_covector(
        x[i], previous[i], multiplier[i], metric, rho);
    squared += value.squaredNorm();
  }
  return std::sqrt(squared);
}

void update_support_diagnostics(
  sceneid_result_t& result, sceneid_problem_t const& problem,
  sceneid_config_t const& config) {
  result.max_normalized_wrench = 0.0;
  result.max_separated_force = 0.0;
  result.support_warning = false;
  Scalar mass_sum = 0.0;
  Scalar const gravity = config.gravity.norm();
  for (std::size_t i = 0; i < problem.stones.size(); ++i) {
    Scalar const mass = problem.scene.body(problem.stones[i].entity)
                          .model().inertial().mass;
    mass_sum += mass;
    if (i >= result.physical.net_wrench.size()) continue;
    Vector6 const& wrench = result.physical.net_wrench[i];
    Scalar const force_scale = mass * gravity;
    Scalar const torque_scale = force_scale * config.pose_length_scale;
    Scalar const normalized = std::sqrt(
      wrench.head<3>().squaredNorm() / (force_scale * force_scale) +
      wrench.tail<3>().squaredNorm() / (torque_scale * torque_scale));
    result.max_normalized_wrench = std::max(
      result.max_normalized_wrench, normalized);
  }
  for (auto const& contact : result.physical.contact_forces) {
    if (contact.gap > config.complementarity_gap) {
      result.max_separated_force = std::max(
        result.max_separated_force, contact.force.norm());
    }
  }
  Scalar const average_force = mass_sum / problem.stones.size() * gravity;
  result.support_warning = result.max_normalized_wrench > 0.5 ||
    result.max_separated_force > 0.1 * average_force;
}

} // namespace

SceneIdentifier::SceneIdentifier(sceneid_config_t config)
  : config_(std::move(config)) {}

sceneid_result_t SceneIdentifier::solve(sceneid_problem_t const& problem) const {
  return solve(problem, [&](std::span<pose_t const> poses) {
    return evaluate_sceneid_scan(problem, config_, poses);
  });
}

sceneid_result_t SceneIdentifier::solve(
  sceneid_problem_t const& input,
  sceneid_scan_evaluator_t const& scan) const {
  sceneid_result_t result;
  sceneid_detail::progress_scope_t progress(config_, "solve", result);
  try {
    if (!valid_outer_config(config_)) {
      throw std::invalid_argument("sceneid consensus configuration is invalid");
    }
    std::vector<pose_t> seed = sceneid_detail::validate_and_resolve_poses(
      input, config_, {});
    sceneid_problem_t problem = input;
    auto const information = sceneid_detail::scan_information(
      problem, config_, seed, scan(seed));
    std::vector<bool> const occluded =
      resolve_occluded_priors(problem, config_, information);
    result.entities.reserve(problem.stones.size());
    for (auto const& stone : problem.stones) {
      result.entities.push_back(stone.entity);
    }
    vectors_t x(seed.size(), Vector6::Zero());
    vectors_t z = x;
    vectors_t multiplier = x;
    Scalar const rho = consensus_penalty(problem, config_, information);
    result.consensus.penalty = rho;

    // The physical block contains the gap restoration routine. Use its
    // feasible proposal as the common chart seed when execution penetrated.
    auto initial_gaps = screen_sceneid_gaps(problem, config_, seed);
    sceneid_detail::progress_log(config_, "initial", "stones=", problem.stones.size(),
      " points=", problem.observation.points.cols(), " worst_gap=", initial_gaps.worst_gap,
      " nonpenetrating=", initial_gaps.nonpenetrating, " penalty=", rho,
      " occluded=", std::count(occluded.begin(), occluded.end(), true));
    if (!initial_gaps.nonpenetrating) {
      sceneid_detail::progress_log(config_, "initial", "restoring penetrating prior");
      auto restored = solve_sceneid_physical_proximal(
        problem, config_, seed, seed, multiplier, rho, z);
      result.physical = restored;
      if (!restored.gaps.nonpenetrating) {
        result.status = sceneid_status_e::physically_infeasible;
        update_proposal(
          result, problem, config_, occluded, restored.poses, scan);
        return result;
      }
      if (!restored.force_solver.converged) {
        result.status = sceneid_status_e::numerical_failure;
        update_proposal(
          result, problem, config_, occluded, restored.poses, scan);
        return result;
      }
      seed = restored.poses;
    }
    update_proposal(result, problem, config_, occluded, seed, scan);
    Matrix6 const metric = sceneid_detail::pose_metric(
      config_.pose_length_scale);
    for (std::size_t iter = 0; iter < config_.consensus_max_iterations;
         ++iter) {
      sceneid_detail::progress_log(config_, "consensus", "iteration=", iter + 1,
        "/", config_.consensus_max_iterations);
      std::vector<pose_t> const previous_poses =
        sceneid_detail::chart_poses(seed, z);
      // The ICP solve only accepts decreases of its objective, so an
      // unfinished solve is still an inexact proximal step. Consensus
      // convergence is claimed only after a converged one.
      result.icp = solve_sceneid_icp_proximal(
        problem, config_, seed, previous_poses, multiplier, rho, x, scan);
      if (result.icp.status == sceneid_icp_status_e::numerical_failure) {
        result.status = sceneid_status_e::numerical_failure;
        return result;
      }
      result.physical = solve_sceneid_physical_proximal(
        problem, config_, seed, result.icp.poses, multiplier, rho, z);
      if (result.physical.status != sceneid_physical_status_e::converged ||
          !result.physical.gaps.nonpenetrating) {
        result.status = physical_failure(result.physical.status);
        if (result.physical.status == sceneid_physical_status_e::converged) {
          result.status = sceneid_status_e::physically_infeasible;
        }
        if (!result.physical.poses.empty()) {
          update_proposal(result, problem, config_, occluded,
                          result.physical.poses, scan);
        }
        return result;
      }

      vectors_t diff(z.size());
      vectors_t next_multiplier = multiplier;
      for (std::size_t i = 0; i < z.size(); ++i) {
        diff[i] = sceneid_detail::consensus_residual(
          result.icp.poses[i], result.physical.poses[i]);
        next_multiplier[i] += rho * metric * diff[i];
      }
      result.consensus.primal_residual =
        sceneid_detail::metric_norm(diff, metric);
      result.consensus.dual_residual = dual_norm(
        result.icp.poses, result.physical.poses, previous_poses,
        multiplier, next_multiplier, metric, rho);
      if (!std::isfinite(result.consensus.primal_residual) ||
          !std::isfinite(result.consensus.dual_residual)) {
        result.status = sceneid_status_e::numerical_failure;
        return result;
      }
      // Both subproblems succeeded: now update both poses and the dual.
      x = result.icp.coordinates;
      z = result.physical.coordinates;
      multiplier = std::move(next_multiplier);
      result.consensus.multiplier = multiplier;
      result.consensus.iterations = iter + 1;
      update_proposal(result, problem, config_, occluded,
                      result.physical.poses, scan);
      update_support_diagnostics(result, problem, config_);
      sceneid_detail::progress_log(config_, "consensus", "iteration=", iter + 1,
        " primal=", result.consensus.primal_residual,
        " dual=", result.consensus.dual_residual,
        " scan_loss=", result.proposed_scan.loss,
        " worst_gap=", result.gap_screen.worst_gap,
        " placed_inliers=", result.placed_evidence.inliers,
        " placed_rmse=", result.placed_evidence.rmse);
      if (result.icp.status == sceneid_icp_status_e::converged &&
          result.consensus.primal_residual <=
            config_.consensus_primal_tolerance &&
          result.consensus.dual_residual <=
            config_.consensus_dual_tolerance) {
        result.consensus.converged = true;
        break;
      }
    }
    if (!result.consensus.converged) {
      result.status = result.icp.status == sceneid_icp_status_e::converged ?
        sceneid_status_e::iteration_limit : icp_failure(result.icp.status);
      return result;
    }

    // Check the physical copy, not the ICP copy or their average.
    if (!result.gap_screen.nonpenetrating ||
        !result.physical.force_solver.converged) {
      result.status = sceneid_status_e::physically_infeasible;
      return result;
    }
    if (result.placed_evidence.inliers < config_.min_placed_inliers ||
        result.placed_evidence.min_information <
          config_.min_placed_information) {
      result.status = sceneid_status_e::insufficient_observation;
      return result;
    }
    if (!std::isfinite(result.placed_evidence.rmse) ||
        result.placed_evidence.rmse >
          config_.max_placed_rmse_sigma * config_.scan_sigma ||
        result.proposed_scan.loss * config_.reference_scan_points /
          static_cast<Scalar>(problem.observation.points.cols()) >
          config_.max_mean_scan_cost) {
      result.status = sceneid_status_e::poor_fit;
      return result;
    }
    result.snapshot = sceneid_detail::posed_snapshot(
      problem, result.proposed_poses, true);
    result.status = sceneid_status_e::identified;
  } catch (std::invalid_argument const& error) {
    sceneid_detail::progress_log(config_, "error", error.what());
    result.status = sceneid_status_e::invalid_problem;
  } catch (std::runtime_error const& error) {
    sceneid_detail::progress_log(config_, "error", error.what());
    result.status = sceneid_status_e::numerical_failure;
  }
  return result;
}

} // namespace stacking_core
