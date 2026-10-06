#include "evidence.hpp"

#include "scan.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace stacking_core::sceneid_detail {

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
  std::vector<sceneid_evidence_t> out;
  out.reserve(problem.stones.size());
  for (std::size_t i = 0; i < problem.stones.size(); ++i) {
    auto const& stone = problem.stones[i];
    auto const& surface = *stone.surface;
    sceneid_evidence_t evidence;
    evidence.entity = stone.entity;
    evidence.inliers = scan.stones[i].inliers;
    evidence.rmse = scan.stones[i].rmse;
    evidence.prior_carried = evidence.inliers == 0;
    evidence.translation_change =
      (poses[i].position - initial[i].position).norm();
    evidence.rotation_change = poses[i].orientation.angularDistance(
      initial[i].orientation);

    Matrix6 information = Matrix6::Zero();
    Matrix3 const R = poses[i].orientation.toRotationMatrix();
    for (auto const& match : scan.matches) {
      if (match.entity != stone.entity) continue;
      Vector3 const body_point = transform_point(
        surface.body_from_surface,
        surface.points_surface.col(static_cast<Eigen::Index>(match.sample_index)));
      Matrix36 jac;
      jac.leftCols<3>() = config.pose_length_scale / config.scan_sigma *
                          Matrix3::Identity();
      jac.rightCols<3>() = -R * skew(body_point) / config.scan_sigma;
      Scalar const distance = match.distance / config.scan_sigma;
      Scalar const weight = distance <= config.huber_delta || distance == 0.0 ?
        1.0 : config.huber_delta / distance;
      information += weight / config.reference_scan_points *
                     jac.transpose() * jac;
    }
    Eigen::SelfAdjointEigenSolver<Matrix6> eig(information);
    if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite()) {
      throw std::runtime_error("sceneid pose information is nonfinite");
    }
    evidence.min_information = std::max(0.0, eig.eigenvalues()[0]);

    std::size_t nearby = 0;
    for (Eigen::Index j = 0; j < problem.observation.points.cols(); ++j) {
      Scalar closest = std::numeric_limits<Scalar>::infinity();
      for (auto const& sample : initial_samples) {
        if (sample.stone_index != i) continue;
        closest = std::min(
          closest,
          (sample.point - problem.observation.points.col(j)).squaredNorm());
      }
      if (closest <= cutoff_sq) ++nearby;
    }
    if (nearby > 0) {
      evidence.initial_coverage = std::min(
        1.0, static_cast<Scalar>(evidence.inliers) /
               static_cast<Scalar>(nearby));
    }
    out.push_back(evidence);
  }
  return out;
}

} // namespace stacking_core::sceneid_detail
