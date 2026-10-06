#include <stacking_core/sceneid/cuda.hpp>
#include <stacking_core/sceneid/solver.hpp>

#include "../scan.hpp"
#include "scan_kernel.hpp"

#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace stacking_core {

struct SceneIdCudaScan::impl {
  sceneid_problem_t problem;
  sceneid_config_t config;
  std::vector<sceneid_detail::sample_t> samples;
  sceneid_detail::cuda_scan_workspace_t* workspace = nullptr;
  mutable std::mutex mutex;

  impl(sceneid_problem_t const& source, sceneid_config_t const& settings)
    : problem(source), config(settings) {
    (void) sceneid_detail::validate_and_resolve_poses(problem, config, {});
    std::vector<sceneid_detail::cuda_scan_point_t> points;
    points.reserve(static_cast<std::size_t>(problem.observation.points.cols()));
    for (Eigen::Index i = 0; i < problem.observation.points.cols(); ++i) {
      Vector3 const point = problem.observation.points.col(i);
      points.push_back({point.x(), point.y(), point.z()});
    }
    std::vector<sceneid_detail::cuda_scan_sample_t> packed;
    for (std::size_t i = 0; i < problem.stones.size(); ++i) {
      if (i > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("sceneid CUDA has too many stones");
      }
      sceneid_surface_t const& surface = *problem.stones[i].surface;
      for (Eigen::Index j = 0; j < surface.points_surface.cols(); ++j) {
        Vector3 const body_point = transform_point(
          surface.body_from_surface, surface.points_surface.col(j));
        if (!body_point.allFinite()) {
          throw std::invalid_argument("sceneid CUDA body sample is nonfinite");
        }
        packed.push_back({
          {body_point.x(), body_point.y(), body_point.z()},
          static_cast<std::uint32_t>(i),
        });
        samples.push_back({body_point, i, static_cast<std::size_t>(j)});
      }
    }
    workspace = sceneid_detail::create_cuda_scan_workspace(
      points, packed, config.outlier_cutoff);
  }

  ~impl() {
    sceneid_detail::destroy_cuda_scan_workspace(workspace);
  }
};

SceneIdCudaScan::SceneIdCudaScan(
  sceneid_problem_t const& problem, sceneid_config_t const& config)
  : impl_(std::make_unique<impl>(problem, config)) {}

SceneIdCudaScan::~SceneIdCudaScan() = default;
SceneIdCudaScan::SceneIdCudaScan(SceneIdCudaScan&&) noexcept = default;
SceneIdCudaScan& SceneIdCudaScan::operator=(SceneIdCudaScan&&) noexcept = default;

std::size_t SceneIdCudaScan::stone_count() const noexcept {
  return impl_->problem.stones.size();
}

sceneid_result_t SceneIdCudaScan::solve() const {
  return SceneIdentifier(impl_->config).solve(
    impl_->problem, [this](std::span<pose_t const> poses) {
      return evaluate(poses);
    });
}

sceneid_scan_evaluation_t SceneIdCudaScan::evaluate(
  std::span<pose_t const> poses) const {
  std::vector<pose_t> const resolved =
    sceneid_detail::validate_and_resolve_poses(
      impl_->problem, impl_->config, poses);
  std::vector<sceneid_detail::cuda_scan_pose_t> packed;
  packed.reserve(resolved.size());
  for (pose_t const& pose : resolved) {
    packed.push_back({
      {pose.position.x(), pose.position.y(), pose.position.z()},
      {pose.orientation.x(), pose.orientation.y(),
       pose.orientation.z(), pose.orientation.w()},
    });
  }
  std::lock_guard lock(impl_->mutex);
  auto const found = sceneid_detail::cuda_nearest_samples(
    *impl_->workspace, packed);
  std::vector<sceneid_detail::nearest_t> nearest;
  nearest.reserve(found.size());
  for (auto const& match : found) {
    nearest.push_back({match.sample_index, match.squared_distance});
  }
  return sceneid_detail::reduce_scan_matches(
    impl_->problem, impl_->config, impl_->samples, nearest);
}

sceneid_scan_evaluation_t evaluate_sceneid_scan_cuda(
  sceneid_problem_t const& problem, sceneid_config_t const& config,
  std::span<pose_t const> poses) {
  return SceneIdCudaScan(problem, config).evaluate(poses);
}

} // namespace stacking_core
