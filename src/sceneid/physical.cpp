#include <stacking_core/sceneid/physical.hpp>

#include "chart.hpp"
#include "progress.hpp"
#include "physical_force.hpp"
#include "scan.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stacking_core {
namespace {

using vectors_t = std::vector<Vector6>;

struct physical_state_t {
  vectors_t coordinates;
  std::vector<pose_t> poses;
  sceneid_detail::force_evaluation_t force;
  Scalar prior_cost = 0.0;
  Scalar objective = std::numeric_limits<Scalar>::infinity();
};

Scalar pose_prior(
  sceneid_problem_t const& problem, sceneid_config_t const& config,
  std::span<pose_t const> poses) {
  Scalar cost = 0.0;
  for (std::size_t i = 0; i < poses.size(); ++i) {
    sceneid_stone_t const& stone = problem.stones[i];
    pose_t const& ref = problem.scene.body(stone.entity).frameFromBody();
    Scalar const translation = (poses[i].position - ref.position).norm() /
      sceneid_detail::translation_sigma(config, stone);
    Scalar const rotation = poses[i].orientation.angularDistance(
      ref.orientation) / sceneid_detail::rotation_sigma(config, stone);
    cost += 0.5 * (translation * translation + rotation * rotation);
  }
  return cost;
}

Scalar consensus_cost(
  std::span<pose_t const> icp_poses, std::span<pose_t const> poses,
  std::span<Vector6 const> multiplier, Matrix6 const& metric, Scalar rho) {
  Scalar cost = 0.0;
  for (std::size_t i = 0; i < poses.size(); ++i) {
    cost += sceneid_detail::consensus_cost(
      icp_poses[i], poses[i], multiplier[i], metric, rho);
  }
  return cost;
}

physical_state_t evaluate_state(
  sceneid_problem_t const& problem, sceneid_config_t const& config,
  std::span<pose_t const> seed, std::span<pose_t const> icp_poses,
  std::span<Vector6 const> multiplier, Scalar rho,
  Matrix6 const& metric, vectors_t coords,
  sceneid_detail::force_warm_t const& warm) {
  physical_state_t state;
  state.coordinates = std::move(coords);
  state.poses = sceneid_detail::chart_poses(seed, state.coordinates);
  state.force = sceneid_detail::evaluate_physical_force(
    problem, config, state.poses, warm);
  if (!state.force.converged) return state;
  state.prior_cost = pose_prior(problem, config, state.poses);
  state.objective = state.prior_cost + state.force.cost +
    consensus_cost(icp_poses, state.poses, multiplier, metric, rho);
  return state;
}

// Gradient of the objective at a converged force solve, in chart coordinates.
vectors_t objective_gradient(
  sceneid_problem_t const& problem, sceneid_config_t const& config,
  physical_state_t const& state,
  std::span<pose_t const> icp_poses, std::span<Vector6 const> multiplier,
  Scalar rho, Matrix6 const& metric) {
  vectors_t grad(state.poses.size());
  for (std::size_t i = 0; i < state.poses.size(); ++i) {
    sceneid_stone_t const& stone = problem.stones[i];
    pose_t const& pose = state.poses[i];
    pose_t const& ref = problem.scene.body(stone.entity).frameFromBody();
    // The prior's rotation log is the relative rotation vector, whose right
    // Jacobian maps it to itself.
    Vector6 const prior = sceneid_detail::consensus_residual(pose, ref);
    Vector6 value = state.force.grad[i] +
      sceneid_detail::consensus_z_covector(
        icp_poses[i], pose, multiplier[i], metric, rho);
    Scalar const sigma_t = sceneid_detail::translation_sigma(config, stone);
    Scalar const sigma_r = sceneid_detail::rotation_sigma(config, stone);
    value.head<3>() += prior.head<3>() / (sigma_t * sigma_t);
    value.tail<3>() += prior.tail<3>() / (sigma_r * sigma_r);
    grad[i].head<3>() = value.head<3>();
    grad[i].tail<3>() = sceneid_detail::right_jacobian(
      state.coordinates[i].tail<3>()).transpose() * value.tail<3>();
  }
  return grad;
}

Scalar penetration_merit(
  sceneid_gap_evaluation_t const& gaps, Scalar tolerance) {
  Scalar value = 0.0;
  for (auto const& contact : gaps.contacts) {
    Scalar const depth = std::max(0.0, -tolerance - contact.gap);
    value += depth * depth;
  }
  return value;
}

std::vector<Matrix6> local_metric(
  sceneid_problem_t const& problem, sceneid_config_t const& config,
  Scalar rho, Matrix6 const& metric) {
  std::vector<Matrix6> hess;
  hess.reserve(problem.stones.size());
  for (auto const& stone : problem.stones) {
    Scalar const sigma_t = sceneid_detail::translation_sigma(config, stone);
    Scalar const sigma_r = sceneid_detail::rotation_sigma(config, stone);
    Matrix6 h = rho * metric;
    h.topLeftCorner<3, 3>().diagonal().array() += 1.0 / (sigma_t * sigma_t);
    h.bottomRightCorner<3, 3>().diagonal().array() += 1.0 / (sigma_r * sigma_r);
    h.diagonal().array() += 1e-6;
    hess.push_back(h.inverse());
  }
  return hess;
}

struct gap_constraint_t {
  Scalar gap;
  vectors_t jac;
};

std::vector<gap_constraint_t> gap_constraints(
  sceneid_problem_t const& problem, std::span<Vector6 const> coords,
  std::span<diffable_contact_feature_t const> features) {
  std::unordered_map<EntityId, std::size_t> stone_index;
  for (std::size_t i = 0; i < problem.stones.size(); ++i) {
    stone_index.emplace(problem.stones[i].entity, i);
  }
  std::vector<gap_constraint_t> out;
  for (auto const& feature : features) {
    gap_constraint_t item {
      .gap = feature.gap,
      .jac = vectors_t(coords.size(), Vector6::Zero()),
    };
    EntityId const ids[] = {feature.pair.first.entity,
                            feature.pair.second.entity};
    for (int side = 0; side < 2; ++side) {
      auto const iter = stone_index.find(ids[side]);
      if (iter == stone_index.end()) continue;
      std::size_t const i = iter->second;
      item.jac[i].head<3>() =
        feature.d_gap.middleCols<3>(6 * side).transpose();
      item.jac[i].tail<3>() =
        sceneid_detail::right_jacobian(coords[i].tail<3>()).transpose() *
        feature.d_gap.middleCols<3>(6 * side + 3).transpose();
    }
    out.push_back(std::move(item));
  }
  return out;
}

// Projection onto linearized gap halfspaces in the positive definite local
// metric. Every constraint may depend on both stones in the pair. Hildreth's
// dual coordinate ascent releases a push that a later constraint made
// unnecessary, so it converges to the projection onto the intersection.
void project_gaps(
  vectors_t& step, std::span<gap_constraint_t const> constraints,
  std::span<Matrix6 const> inverse_hess, Scalar tolerance) {
  std::vector<Scalar> multiplier(constraints.size(), 0.0);
  for (int pass = 0; pass < 100; ++pass) {
    Scalar largest = 0.0;
    for (std::size_t k = 0; k < constraints.size(); ++k) {
      auto const& constraint = constraints[k];
      Scalar value = constraint.gap + tolerance;
      Scalar denom = 0.0;
      for (std::size_t i = 0; i < step.size(); ++i) {
        value += constraint.jac[i].dot(step[i]);
        denom += constraint.jac[i].dot(
          inverse_hess[i] * constraint.jac[i]);
      }
      if (denom <= 1e-16) continue;
      Scalar const scale = std::max(-multiplier[k], -value / denom);
      if (scale == 0.0) continue;
      largest = std::max(largest, std::abs(scale) * denom);
      multiplier[k] += scale;
      for (std::size_t i = 0; i < step.size(); ++i) {
        step[i] += scale * inverse_hess[i] * constraint.jac[i];
      }
    }
    if (largest < 1e-9) break;
  }
}

bool inside_chart(std::span<Vector6 const> coords) {
  for (auto const& value : coords) {
    if (!value.allFinite() || value.tail<3>().norm() >= 1.5) return false;
  }
  return true;
}

vectors_t add_step(std::span<Vector6 const> coords,
                   std::span<Vector6 const> step, Scalar scale) {
  vectors_t next(coords.begin(), coords.end());
  for (std::size_t i = 0; i < coords.size(); ++i) {
    next[i] += scale * step[i];
  }
  return next;
}

bool valid_config(sceneid_config_t const& config) {
  auto positive = [](Scalar x) { return std::isfinite(x) && x > 0.0; };
  auto nonnegative = [](Scalar x) { return std::isfinite(x) && x >= 0.0; };
  return config.gravity.allFinite() && positive(config.gravity.norm()) &&
    nonnegative(config.equilibrium_weight) &&
    nonnegative(config.complementarity_weight) &&
    positive(config.force_regularization) &&
    positive(config.contact_band) &&
    config.contact_band > config.penetration_tolerance &&
    nonnegative(config.complementarity_gap) &&
    positive(config.physical_trust_radius) &&
    positive(config.physical_stationarity_tolerance) &&
    config.physical_max_iterations > 0 &&
    config.force_solver.max_iters > 0 &&
    positive(config.force_solver.tol_abs) &&
    nonnegative(config.force_solver.tol_rel);
}

void copy_state(sceneid_physical_prox_result_t& result,
                physical_state_t const& state) {
  result.coordinates = state.coordinates;
  result.poses = state.poses;
  result.gaps = state.force.gaps;
  result.contact_forces = state.force.contacts;
  result.net_wrench = state.force.net_wrench;
  result.force_solver = state.force.stats;
  result.prior_cost = state.prior_cost;
  result.force_cost = state.force.cost;
  result.objective = state.objective;
}

} // namespace

sceneid_physical_prox_result_t solve_sceneid_physical_proximal(
  sceneid_problem_t const& problem, sceneid_config_t const& config,
  std::span<pose_t const> chart_seed, std::span<pose_t const> icp_poses,
  std::span<Vector6 const> multiplier, Scalar rho,
  std::span<Vector6 const> initial) {
  std::size_t const count = problem.stones.size();
  if (chart_seed.size() != count || icp_poses.size() != count ||
      multiplier.size() != count ||
      initial.size() != count || !valid_config(config) ||
      !std::isfinite(config.pose_length_scale) ||
      config.pose_length_scale <= 0.0 ||
      !std::isfinite(rho) || rho <= 0.0 || !inside_chart(initial)) {
    throw std::invalid_argument("sceneid physical proximal inputs are invalid");
  }
  for (std::size_t i = 0; i < count; ++i) {
    if (!is_valid(chart_seed[i]) || !is_valid(icp_poses[i]) ||
        !multiplier[i].allFinite()) {
      throw std::invalid_argument("sceneid physical chart is invalid");
    }
  }
  (void) sceneid_detail::validate_and_resolve_poses(problem, config,
                                                     chart_seed);
  Matrix6 const metric = sceneid_detail::pose_metric(
    config.pose_length_scale);
  Scalar const projection_tolerance = config.penetration_tolerance -
    std::max(1e-8, 0.5 * config.penetration_tolerance);
  auto const inverse_hess = local_metric(problem, config, rho, metric);
  sceneid_physical_prox_result_t result;
  sceneid_detail::progress_scope_t progress(config, "physical", result);
  physical_state_t state = evaluate_state(
    problem, config, chart_seed, icp_poses, multiplier, rho, metric,
    vectors_t(initial.begin(), initial.end()), {});
  copy_state(result, state);

  // Restore overlaps beyond the projection target: execution overlaps
  // before the refinement, and curvature drift of the linearized gap
  // constraints after each refinement step. Restoring to the target, not just
  // to the gate, leaves the refinement a margin; drift is restored only once
  // it has used half of that margin. A restoration step never gives up the
  // gate or a converged force solve that the state already has.
  auto restore = [&](Scalar trigger) {
    if (state.force.gaps.worst_gap >= -trigger) return;
    for (std::size_t iter = 0;
         state.force.gaps.worst_gap < -projection_tolerance && iter < 100;
         ++iter) {
      sceneid_detail::progress_log(config, "restoration", "iteration=",
        iter + 1, "/100 worst_gap=", state.force.gaps.worst_gap);
      auto constraints = gap_constraints(
        problem, state.coordinates, state.force.features);
      vectors_t step(count, Vector6::Zero());
      project_gaps(step, constraints, inverse_hess, projection_tolerance);
      Scalar const norm = sceneid_detail::metric_norm(step, metric);
      if (!std::isfinite(norm) || norm < 1e-9) return;
      Scalar const scale = std::min(1.0, config.physical_trust_radius / norm);
      Scalar const old_violation = penetration_merit(
        state.force.gaps, projection_tolerance);
      bool accepted = false;
      for (int trial = 0; trial < 16; ++trial) {
        Scalar const alpha = scale * std::ldexp(1.0, -trial);
        vectors_t candidate = add_step(state.coordinates, step, alpha);
        if (!inside_chart(candidate)) continue;
        physical_state_t next = evaluate_state(
          problem, config, chart_seed, icp_poses, multiplier, rho, metric,
          std::move(candidate), state.force.warm);
        if ((state.force.gaps.nonpenetrating &&
             !next.force.gaps.nonpenetrating) ||
            (state.force.converged && !next.force.converged)) continue;
        Scalar const violation = penetration_merit(
          next.force.gaps, projection_tolerance);
        if (violation < old_violation - 1e-14 ||
            next.force.gaps.worst_gap >= -projection_tolerance) {
          state = std::move(next);
          accepted = true;
          ++result.restoration_iterations;
          copy_state(result, state);
          break;
        }
      }
      if (!accepted) return;
    }
  };
  restore(projection_tolerance);
  if (!state.force.gaps.nonpenetrating) {
    result.status = sceneid_physical_status_e::infeasible;
    return result;
  }
  if (!state.force.converged) {
    result.status = sceneid_physical_status_e::force_failure;
    return result;
  }

  Scalar radius = config.physical_trust_radius;
  for (std::size_t iter = 0; iter < config.physical_max_iterations; ++iter) {
    sceneid_detail::progress_log(config, "physical", "iteration=", iter + 1,
      "/", config.physical_max_iterations,
      " objective=", state.objective, " prior_cost=", state.prior_cost,
      " force_cost=", state.force.cost, " worst_gap=", state.force.gaps.worst_gap,
      " force_iters=", state.force.stats.iters,
      " force_converged=", state.force.converged);
    vectors_t const grad = objective_gradient(
      problem, config, state, icp_poses, multiplier, rho, metric);
    vectors_t step(count, Vector6::Zero());
    for (std::size_t i = 0; i < count; ++i) {
      step[i] = -inverse_hess[i] * grad[i];
    }
    // An accepted state may sit slightly below the projection target. Only
    // forbid going deeper; pushing it back out would make the projected step
    // an ascent direction with a nonvanishing stationarity measure.
    auto constraints = gap_constraints(
      problem, state.coordinates, state.force.features);
    for (auto& constraint : constraints) {
      constraint.gap = std::max(constraint.gap, -projection_tolerance);
    }
    project_gaps(step, constraints, inverse_hess, projection_tolerance);
    result.stationarity = sceneid_detail::metric_norm(step, metric);
    result.iterations = iter;
    sceneid_detail::progress_log(config, "physical", "iteration=", iter + 1,
      " stationarity=", result.stationarity, " radius=", radius,
      " accepted_steps=", result.accepted_steps);
    if (!std::isfinite(result.stationarity)) {
      result.status = sceneid_physical_status_e::numerical_failure;
      return result;
    }
    if (result.stationarity <= config.physical_stationarity_tolerance) {
      result.status = sceneid_physical_status_e::converged;
      return result;
    }
    Scalar const scale = std::min(1.0, radius / result.stationarity);
    bool accepted = false;
    for (int trial = 0; trial < 20; ++trial) {
      Scalar const alpha = scale * std::ldexp(1.0, -trial);
      vectors_t candidate = add_step(state.coordinates, step, alpha);
      if (!inside_chart(candidate)) continue;
      physical_state_t next = evaluate_state(
        problem, config, chart_seed, icp_poses, multiplier, rho, metric,
        std::move(candidate), state.force.warm);
      if (!next.force.converged || !next.force.gaps.nonpenetrating ||
          !std::isfinite(next.objective)) continue;
      if (next.objective < state.objective -
          1e-12 * std::max(1.0, std::abs(state.objective))) {
        result.step_norm = alpha * result.stationarity;
        state = std::move(next);
        ++result.accepted_steps;
        accepted = true;
        copy_state(result, state);
        restore(0.5 * (projection_tolerance + config.penetration_tolerance));
        radius = std::min(config.physical_trust_radius, radius * 1.5);
        break;
      }
    }
    result.iterations = iter + 1;
    if (!accepted) {
      radius *= 0.25;
      if (radius < 1e-7) {
        result.status = sceneid_physical_status_e::stagnated;
        return result;
      }
    }
  }
  result.status = sceneid_physical_status_e::iteration_limit;
  return result;
}

} // namespace stacking_core
