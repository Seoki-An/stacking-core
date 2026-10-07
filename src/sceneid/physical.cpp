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
  sceneid_problem_t const& problem, std::span<pose_t const> poses) {
  Scalar cost = 0.0;
  for (std::size_t i = 0; i < poses.size(); ++i) {
    sceneid_stone_t const& stone = problem.stones[i];
    pose_t const& ref = problem.scene.body(stone.entity).frameFromBody();
    Scalar const translation = (poses[i].position - ref.position).norm() /
      stone.translation_sigma;
    Scalar const rotation = poses[i].orientation.angularDistance(
      ref.orientation) / stone.rotation_sigma;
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
  std::span<Vector6 const> multiplier,
  Matrix6 const& metric, vectors_t coords,
  sceneid_detail::force_warm_t const& warm) {
  physical_state_t state;
  state.coordinates = std::move(coords);
  state.poses = sceneid_detail::chart_poses(seed, state.coordinates);
  state.force = sceneid_detail::evaluate_physical_force(
    problem, config, state.poses, warm);
  if (!state.force.converged) return state;
  state.prior_cost = pose_prior(problem, state.poses);
  state.objective = state.prior_cost + state.force.cost +
    consensus_cost(icp_poses, state.poses, multiplier, metric,
                   config.consensus_penalty);
  return state;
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
  Matrix6 const& metric) {
  std::vector<Matrix6> hess;
  hess.reserve(problem.stones.size());
  for (auto const& stone : problem.stones) {
    Matrix6 h = config.consensus_penalty * metric;
    h.topLeftCorner<3, 3>().diagonal().array() +=
      1.0 / (stone.translation_sigma * stone.translation_sigma);
    h.bottomRightCorner<3, 3>().diagonal().array() +=
      1.0 / (stone.rotation_sigma * stone.rotation_sigma);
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
// metric. Every constraint may depend on both stones in the pair.
void project_gaps(
  vectors_t& step, std::span<gap_constraint_t const> constraints,
  std::span<Matrix6 const> inverse_hess, Scalar tolerance) {
  for (int pass = 0; pass < 16; ++pass) {
    Scalar largest = 0.0;
    for (auto const& constraint : constraints) {
      Scalar value = constraint.gap + tolerance;
      Scalar denom = 0.0;
      for (std::size_t i = 0; i < step.size(); ++i) {
        value += constraint.jac[i].dot(step[i]);
        denom += constraint.jac[i].dot(
          inverse_hess[i] * constraint.jac[i]);
      }
      if (value >= 0.0 || denom <= 1e-16) continue;
      largest = std::max(largest, -value);
      Scalar const scale = -value / denom;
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
  std::span<Vector6 const> multiplier,
  std::span<Vector6 const> initial) {
  std::size_t const count = problem.stones.size();
  if (chart_seed.size() != count || icp_poses.size() != count ||
      multiplier.size() != count ||
      initial.size() != count || !valid_config(config) ||
      !std::isfinite(config.pose_length_scale) ||
      config.pose_length_scale <= 0.0 ||
      !std::isfinite(config.consensus_penalty) ||
      config.consensus_penalty <= 0.0 || !inside_chart(initial)) {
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
  auto const inverse_hess = local_metric(problem, config, metric);
  sceneid_physical_prox_result_t result;
  sceneid_detail::progress_scope_t progress(config, "physical", result);
  physical_state_t state = evaluate_state(
    problem, config, chart_seed, icp_poses, multiplier, metric,
    vectors_t(initial.begin(), initial.end()), {});
  copy_state(result, state);

  // Restore small execution overlaps before minimizing the physical cost.
  for (std::size_t iter = 0; !state.force.gaps.nonpenetrating && iter < 100;
       ++iter) {
    sceneid_detail::progress_log(config, "restoration", "iteration=", iter + 1,
      "/100 worst_gap=", state.force.gaps.worst_gap);
    auto constraints = gap_constraints(
      problem, state.coordinates, state.force.features);
    vectors_t step(count, Vector6::Zero());
    project_gaps(step, constraints, inverse_hess, projection_tolerance);
    Scalar const norm = sceneid_detail::metric_norm(step, metric);
    if (!std::isfinite(norm) || norm < 1e-9) break;
    Scalar const scale = std::min(1.0, config.physical_trust_radius / norm);
    Scalar const old_violation = penetration_merit(
      state.force.gaps, config.penetration_tolerance);
    bool accepted = false;
    for (int trial = 0; trial < 16; ++trial) {
      Scalar const alpha = scale * std::ldexp(1.0, -trial);
      vectors_t candidate = add_step(state.coordinates, step, alpha);
      if (!inside_chart(candidate)) continue;
      physical_state_t next = evaluate_state(
        problem, config, chart_seed, icp_poses, multiplier, metric,
        std::move(candidate), state.force.warm);
      Scalar const violation = penetration_merit(
        next.force.gaps, config.penetration_tolerance);
      if (violation < old_violation - 1e-14 ||
          next.force.gaps.nonpenetrating) {
        state = std::move(next);
        accepted = true;
        ++result.restoration_iterations;
        copy_state(result, state);
        break;
      }
    }
    if (!accepted) break;
  }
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
      "/", config.physical_max_iterations, " computing_force_gradient",
      " objective=", state.objective, " prior_cost=", state.prior_cost,
      " force_cost=", state.force.cost, " worst_gap=", state.force.gaps.worst_gap,
      " force_iters=", state.force.stats.iters,
      " force_converged=", state.force.converged);
    vectors_t grad(count, Vector6::Zero());
    bool derivative_ok = true;
    for (std::size_t i = 0; i < count && derivative_ok; ++i) {
      for (int axis = 0; axis < 6; ++axis) {
        Scalar const h = axis < 3 ?
          1e-5 * config.pose_length_scale : 1e-5;
        vectors_t plus = state.coordinates;
        vectors_t minus = state.coordinates;
        plus[i][axis] += h;
        minus[i][axis] -= h;
        if (!inside_chart(plus) || !inside_chart(minus)) {
          derivative_ok = false;
          break;
        }
        auto above = evaluate_state(
          problem, config, chart_seed, icp_poses, multiplier, metric,
          std::move(plus), state.force.warm);
        auto below = evaluate_state(
          problem, config, chart_seed, icp_poses, multiplier, metric,
          std::move(minus), state.force.warm);
        if (!above.force.converged || !below.force.converged ||
            !std::isfinite(above.objective) ||
            !std::isfinite(below.objective)) {
          derivative_ok = false;
          break;
        }
        grad[i][axis] = (above.objective - below.objective) / (2.0 * h);
      }
    }
    if (!derivative_ok) {
      result.status = sceneid_physical_status_e::force_failure;
      return result;
    }
    vectors_t step(count, Vector6::Zero());
    for (std::size_t i = 0; i < count; ++i) {
      step[i] = -inverse_hess[i] * grad[i];
    }
    auto constraints = gap_constraints(
      problem, state.coordinates, state.force.features);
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
        problem, config, chart_seed, icp_poses, multiplier, metric,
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
