#include "evidence.hpp"

#include "scan.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace stacking_core::sceneid_detail {

std::vector<Matrix6> scan_information(
  sceneid_problem_t const& problem, sceneid_config_t const& config,
  std::span<pose_t const> poses, sceneid_scan_evaluation_t const& scan) {
  std::size_t const count = problem.stones.size();
  std::unordered_map<EntityId, std::size_t> stone_index;
  std::vector<Matrix3> rotation(count);
  for (std::size_t i = 0; i < count; ++i) {
    stone_index.emplace(problem.stones[i].entity, i);
    rotation[i] = poses[i].orientation.toRotationMatrix();
  }
  std::vector<Matrix6> information(count, Matrix6::Zero());
  for (auto const& match : scan.matches) {
    if (!match.entity.valid()) continue;
    std::size_t const i = stone_index.at(match.entity);
    auto const& surface = *problem.stones[i].surface;
    Vector3 const body_point = transform_point(
      surface.body_from_surface,
      surface.points_surface.col(static_cast<Eigen::Index>(match.sample_index)));
    Matrix36 jac;
    jac.leftCols<3>() = config.pose_length_scale / config.scan_sigma *
                        Matrix3::Identity();
    jac.rightCols<3>() = -rotation[i] * skew(body_point) / config.scan_sigma;
    Scalar const distance = match.distance / config.scan_sigma;
    Scalar const weight = distance <= config.huber_delta || distance == 0.0 ?
      1.0 : config.huber_delta / distance;
    information[i] += weight / config.reference_scan_points *
                      jac.transpose() * jac;
  }
  return information;
}

std::vector<sceneid_evidence_t> evaluate_sceneid_evidence(
  sceneid_problem_t const& problem, sceneid_config_t const& config,
  std::span<pose_t const> poses, sceneid_scan_evaluation_t const& scan) {
  if (poses.size() != problem.stones.size() ||
      scan.stones.size() != problem.stones.size() ||
      scan.matches.size() !=
        static_cast<std::size_t>(problem.observation.points.cols())) {
    throw std::invalid_argument("sceneid evidence has invalid inputs");
  }
  std::vector<pose_t> initial;
  initial.reserve(problem.stones.size());
  for (auto const& stone : problem.stones) {
    initial.push_back(problem.scene.body(stone.entity).frameFromBody());
  }
  auto const initial_samples = prepare_samples(problem, initial);
  Scalar const cutoff_sq = config.outlier_cutoff * config.outlier_cutoff;
  std::size_t const count = problem.stones.size();
  auto const information = scan_information(problem, config, poses, scan);

  // Count observed points within the cutoff of each stone's initial pose.
  SampleGrid const grid(initial_samples, config.outlier_cutoff);
  std::vector<std::size_t> nearby(count, 0);
  std::vector<Eigen::Index> last(count, -1);
  for (Eigen::Index j = 0; j < problem.observation.points.cols(); ++j) {
    Vector3 const point = problem.observation.points.col(j);
    grid.visit(point, [&] { return cutoff_sq; }, [&](std::size_t k) {
      std::size_t const i = initial_samples[k].stone_index;
      if (last[i] != j &&
          (initial_samples[k].point - point).squaredNorm() <= cutoff_sq) {
        last[i] = j;
        ++nearby[i];
      }
    });
  }

  std::vector<sceneid_evidence_t> out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    sceneid_evidence_t evidence;
    evidence.entity = problem.stones[i].entity;
    evidence.inliers = scan.stones[i].inliers;
    evidence.rmse = scan.stones[i].rmse;
    evidence.prior_carried = evidence.inliers == 0;
    evidence.translation_change =
      (poses[i].position - initial[i].position).norm();
    evidence.rotation_change = poses[i].orientation.angularDistance(
      initial[i].orientation);
    Eigen::SelfAdjointEigenSolver<Matrix6> eig(information[i]);
    if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite()) {
      throw std::runtime_error("sceneid pose information is nonfinite");
    }
    evidence.min_information = std::max(0.0, eig.eigenvalues()[0]);
    if (nearby[i] > 0) {
      evidence.initial_coverage = std::min(
        1.0, static_cast<Scalar>(evidence.inliers) /
               static_cast<Scalar>(nearby[i]));
    }
    out.push_back(evidence);
  }
  return out;
}

} // namespace stacking_core::sceneid_detail
