#include "scan.hpp"

#include <stacking_core/sceneid/evaluation.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace stacking_core::sceneid_detail {
namespace {

bool positive_finite(Scalar value) {
  return std::isfinite(value) && value > 0.0;
}

} // namespace

Scalar huber(Scalar value, Scalar delta) {
  return value <= delta ? 0.5 * value * value
                        : delta * (value - 0.5 * delta);
}

SampleGrid::SampleGrid(std::span<sample_t const> samples, Scalar cutoff)
  : width_(cutoff * (1.0 + 1e-6)) {
  for (std::size_t i = 0; i < samples.size(); ++i) {
    cells_[cell(samples[i].point)].push_back(i);
  }
}

std::size_t SampleGrid::cell_hash_t::operator()(
  cell_t const& cell) const noexcept {
  std::uint64_t value =
    static_cast<std::uint64_t>(cell[0]) * 0x9e3779b185ebca87ull ^
    static_cast<std::uint64_t>(cell[1]) * 0xc2b2ae3d27d4eb4full ^
    static_cast<std::uint64_t>(cell[2]) * 0x165667b19e3779f9ull;
  value ^= value >> 33;
  value *= 0xff51afd7ed558ccdull;
  return static_cast<std::size_t>(value ^ (value >> 33));
}

std::vector<pose_t> validate_and_resolve_poses(
  sceneid_problem_t const& problem,
  sceneid_config_t const& config,
  std::span<pose_t const> poses) {
  if (!positive_finite(config.scan_sigma) ||
      !positive_finite(config.huber_delta) ||
      !positive_finite(config.outlier_cutoff) ||
      !positive_finite(config.reference_scan_points) ||
      !std::isfinite(config.penetration_tolerance) ||
      config.penetration_tolerance < 0.0) {
    throw std::invalid_argument("sceneid configuration has invalid scales");
  }
  if (problem.observation.frame != problem.scene.frame() ||
      problem.observation.points.rows() != 3 ||
      problem.observation.points.cols() == 0 ||
      !problem.observation.points.allFinite()) {
    throw std::invalid_argument(
      "sceneid observation must be a finite 3 x N cloud in the scene frame");
  }
  if (problem.stones.empty() ||
      (!poses.empty() && poses.size() != problem.stones.size())) {
    throw std::invalid_argument("sceneid requires stones and one pose override per stone");
  }
  BodyInstance const* const ground =
    problem.scene.findBody(problem.ground.entity);
  if (ground == nullptr || ground->mobility() != mobility_e::static_body ||
      ground->model().findGeometry(problem.ground.geometry) == nullptr ||
      ground->model().geometry(problem.ground.geometry).type() !=
        geometry_type_e::plane) {
    throw std::invalid_argument("sceneid ground must be a static plane in the scene view");
  }

  std::unordered_set<EntityId> seen;
  std::vector<pose_t> resolved;
  resolved.reserve(problem.stones.size());
  bool placed_found = false;
  for (std::size_t i = 0; i < problem.stones.size(); ++i) {
    sceneid_stone_t const& stone = problem.stones[i];
    BodyInstance const* const body = problem.scene.findBody(stone.entity);
    if (!stone.entity.valid() || !seen.emplace(stone.entity).second ||
        body == nullptr || !body->isMovable() ||
        stone.entity == problem.ground.entity ||
        !body->model().hasInertial() ||
        !positive_finite(body->model().inertial().mass) ||
        !positive_finite(translation_sigma(config, stone)) ||
        !positive_finite(rotation_sigma(config, stone)) ||
        stone.surface == nullptr ||
        !is_valid(stone.surface->body_from_surface) ||
        stone.surface->points_surface.rows() != 3 ||
        stone.surface->points_surface.cols() == 0 ||
        !stone.surface->points_surface.allFinite()) {
      throw std::invalid_argument("sceneid stone has invalid body, surface, or prior");
    }
    bool has_dsf = false;
    for (std::size_t j = 0; j < body->model().geometryCount(); ++j) {
      has_dsf |= body->model().geometry(j).type() == geometry_type_e::dsf_vert;
    }
    if (!has_dsf) {
      throw std::invalid_argument("sceneid stone has no DSF collision geometry");
    }
    pose_t pose = poses.empty() ? body->frameFromBody() : poses[i];
    if (!is_valid(pose)) {
      throw std::invalid_argument("sceneid stone pose is invalid");
    }
    resolved.push_back(std::move(pose));
    placed_found |= stone.entity == problem.placed;
  }
  if (!placed_found) {
    throw std::invalid_argument("sceneid placed entity must be a listed stone");
  }
  for (EntityId id : problem.scene.entityIds()) {
    if (seen.contains(id) || id == problem.ground.entity) {
      continue;
    }
    if (problem.scene.body(id).mobility() != mobility_e::static_body) {
      throw std::invalid_argument(
        "sceneid unlisted bodies in the view must be static supports");
    }
  }
  return resolved;
}

std::vector<sample_t> prepare_samples(
  sceneid_problem_t const& problem,
  std::span<pose_t const> poses) {
  std::vector<sample_t> samples;
  for (std::size_t i = 0; i < problem.stones.size(); ++i) {
    sceneid_surface_t const& surface = *problem.stones[i].surface;
    pose_t const frame_from_surface =
      compose(poses[i], surface.body_from_surface);
    for (Eigen::Index j = 0; j < surface.points_surface.cols(); ++j) {
      Vector3 point = transform_point(
        frame_from_surface, surface.points_surface.col(j));
      if (!point.allFinite()) {
        throw std::invalid_argument("sceneid transformed surface is nonfinite");
      }
      samples.push_back(sample_t {
        .point = std::move(point),
        .stone_index = i,
        .sample_index = static_cast<std::size_t>(j),
      });
    }
  }
  return samples;
}

sceneid_scan_evaluation_t reduce_scan_matches(
  sceneid_problem_t const& problem,
  sceneid_config_t const& config,
  std::span<sample_t const> samples,
  std::span<nearest_t const> nearest) {
  if (nearest.size() !=
      static_cast<std::size_t>(problem.observation.points.cols())) {
    throw std::invalid_argument("sceneid nearest-neighbour count is invalid");
  }
  sceneid_scan_evaluation_t result;
  result.matches.reserve(nearest.size());
  result.stones.reserve(problem.stones.size());
  std::vector<Scalar> squared_sums(problem.stones.size(), 0.0);
  for (sceneid_stone_t const& stone : problem.stones) {
    result.stones.push_back(sceneid_stone_fit_t {.entity = stone.entity});
  }
  Scalar const cutoff_squared =
    config.outlier_cutoff * config.outlier_cutoff;
  Scalar const outlier_cost = huber(
    config.outlier_cutoff / config.scan_sigma, config.huber_delta);
  for (nearest_t const& match : nearest) {
    bool const no_nearby_sample =
      match.sample_index == std::numeric_limits<std::size_t>::max() &&
      std::isinf(match.squared_distance) && match.squared_distance > 0.0;
    if (!no_nearby_sample &&
        (match.sample_index >= samples.size() ||
         !std::isfinite(match.squared_distance) ||
         match.squared_distance < 0.0)) {
      throw std::runtime_error("sceneid nearest-neighbour result is invalid");
    }
    Scalar const distance = std::sqrt(match.squared_distance);
    sceneid_scan_match_t out;
    out.distance = distance;
    if (match.squared_distance <= cutoff_squared) {
      sample_t const& sample = samples[match.sample_index];
      out.entity = problem.stones[sample.stone_index].entity;
      out.sample_index = sample.sample_index;
      ++result.stones[sample.stone_index].inliers;
      squared_sums[sample.stone_index] += match.squared_distance;
      result.loss += huber(distance / config.scan_sigma,
                           config.huber_delta);
    } else {
      result.loss += outlier_cost;
    }
    result.matches.push_back(out);
  }
  result.loss /= config.reference_scan_points;
  for (std::size_t i = 0; i < result.stones.size(); ++i) {
    if (result.stones[i].inliers > 0) {
      result.stones[i].rmse = std::sqrt(
        squared_sums[i] / static_cast<Scalar>(result.stones[i].inliers));
    }
  }
  if (!std::isfinite(result.loss)) {
    throw std::runtime_error("sceneid scan loss is nonfinite");
  }
  return result;
}

} // namespace stacking_core::sceneid_detail

namespace stacking_core {

sceneid_scan_evaluation_t evaluate_sceneid_scan(
  sceneid_problem_t const& problem,
  sceneid_config_t const& config,
  std::span<pose_t const> poses) {
  std::vector<pose_t> const resolved =
    sceneid_detail::validate_and_resolve_poses(problem, config, poses);
  std::vector<sceneid_detail::sample_t> const samples =
    sceneid_detail::prepare_samples(problem, resolved);
  // Every sample beyond the cutoff costs the same outlier branch, so only
  // the nearest sample within it is needed. Ties keep the lowest index.
  sceneid_detail::SampleGrid const grid(samples, config.outlier_cutoff);
  Scalar const cutoff_sq = config.outlier_cutoff * config.outlier_cutoff;
  std::vector<sceneid_detail::nearest_t> nearest;
  nearest.reserve(static_cast<std::size_t>(problem.observation.points.cols()));
  for (Eigen::Index i = 0; i < problem.observation.points.cols(); ++i) {
    Vector3 const point = problem.observation.points.col(i);
    sceneid_detail::nearest_t best {
      .sample_index = std::numeric_limits<std::size_t>::max(),
      .squared_distance = std::numeric_limits<Scalar>::infinity(),
    };
    auto const bound = [&] {
      return std::min(best.squared_distance, cutoff_sq);
    };
    grid.visit(point, bound, [&](std::size_t j) {
      Scalar const distance = (point - samples[j].point).squaredNorm();
      if (distance <= cutoff_sq &&
          (distance < best.squared_distance ||
           (distance == best.squared_distance && j < best.sample_index))) {
        best = sceneid_detail::nearest_t {j, distance};
      }
    });
    nearest.push_back(best);
  }
  return sceneid_detail::reduce_scan_matches(
    problem, config, samples, nearest);
}

} // namespace stacking_core
