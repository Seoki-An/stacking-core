#include <stacking_core/sceneid.hpp>

#include "../../src/sceneid/chart.hpp"
#include "../../src/sceneid/evidence.hpp"
#include "../../src/sceneid/physical_force.hpp"

#ifdef STACKING_CORE_SCENEID_TEST_CUDA
#include <stacking_core/sceneid/cuda.hpp>
#include <cuda_runtime_api.h>
#endif

#include <cmath>
#include <cstdint>
#include <memory>
#include <iostream>
#include <sstream>
#include <source_location>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace stacking_core;

void require(
  bool condition,
  std::source_location location = std::source_location::current()) {
  if (!condition) {
    throw std::runtime_error(
      "sceneid test failed at line " + std::to_string(location.line()));
  }
}

void near(Scalar actual, Scalar expected, Scalar tol = 1e-8) {
  require(std::isfinite(actual));
  require(std::abs(actual - expected) <= tol);
}

std::shared_ptr<BodyModel const> make_stone_model(
  Vector3 const& center_of_mass = Vector3::Zero()) {
  Matrix3X nodes(3, 8);
  Eigen::Index index = 0;
  for (Scalar x : {-0.4, 0.4}) {
    for (Scalar y : {-0.4, 0.4}) {
      for (Scalar z : {-0.4, 0.4}) {
        nodes.col(index++) = Vector3 {x, y, z};
      }
    }
  }
  return std::make_shared<BodyModel>(body_model_config_t {
    .id = BodyModelId {1},
    .inertial = inertial_t {
      .body_from_inertial = pose_t {
        center_of_mass, Quaternion::Identity()},
      .mass = 1.0,
    },
    .geometries = {dsf_vert_geometry_config_t {
      .properties = {.id = GeometryId {1}},
      .nodes = nodes,
      .sharpness = 70,
    }},
  });
}

std::shared_ptr<BodyModel const> make_ground_model() {
  return std::make_shared<BodyModel>(body_model_config_t {
    .id = BodyModelId {2},
    .geometries = {plane_geometry_config_t {
      .properties = {.id = GeometryId {1}},
    }},
  });
}

sceneid_problem_t make_problem() {
  auto stone_model = make_stone_model();
  auto ground_model = make_ground_model();
  auto snapshot = std::make_shared<SceneSnapshot>(scene_snapshot_config_t {
    .frame = FrameId {7},
    .bodies = {
      BodyInstance {body_instance_config_t {
        .id = EntityId {0},
        .model = ground_model,
        .mobility = mobility_e::static_body,
      }},
      BodyInstance {body_instance_config_t {
        .id = EntityId {1},
        .model = stone_model,
        .frame_from_body = pose_t {Vector3 {0, 0, 0.5}, Quaternion::Identity()},
      }},
      BodyInstance {body_instance_config_t {
        .id = EntityId {2},
        .model = stone_model,
        .frame_from_body = pose_t {Vector3 {2, 0, 0.5}, Quaternion::Identity()},
      }},
    },
  });
  auto surface = std::make_shared<sceneid_surface_t>();
  surface->body_from_surface.position = Vector3 {0.1, 0, 0.5};
  surface->points_surface.resize(3, 2);
  surface->points_surface.col(0) = Vector3 {0, 0, 0};
  surface->points_surface.col(1) = Vector3 {0, 0.3, 0};
  Matrix3X points(3, 4);
  points.col(0) = Vector3 {0.1, 0, 1};
  points.col(1) = Vector3 {0.1, 0.3, 1};
  points.col(2) = Vector3 {2.1, 0, 1};
  points.col(3) = Vector3 {50, 0, 0};
  return sceneid_problem_t {
    .scene = SceneView {snapshot, {EntityId {0}, EntityId {1}, EntityId {2}}},
    .observation = sceneid_observation_t {
      .frame = FrameId {7},
      .points = std::move(points),
    },
    .ground = {EntityId {0}, GeometryId {1}},
    .placed = EntityId {2},
    .stones = {
      sceneid_stone_t {.entity = EntityId {1}, .surface = surface},
      sceneid_stone_t {.entity = EntityId {2}, .surface = surface},
    },
  };
}

sceneid_problem_t make_identifiable_problem() {
  sceneid_problem_t problem = make_problem();
  std::vector<BodyInstance> bodies;
  for (std::size_t i = 0; i < problem.scene.snapshot().bodyCount(); ++i) {
    BodyInstance body = problem.scene.snapshot().body(i);
    if (body.id() == EntityId {2}) {
      body.setMotion(motion_t {.linear = Vector3 {1.0, 0.0, 0.0}});
    }
    bodies.push_back(std::move(body));
  }
  auto marker_model = std::make_shared<BodyModel>(body_model_config_t {
    .id = BodyModelId {3},
    .geometries = {point_geometry_config_t {
      .properties = {.id = GeometryId {1}},
    }},
  });
  bodies.push_back(BodyInstance {body_instance_config_t {
    .id = EntityId {3},
    .model = marker_model,
    .frame_from_body = pose_t {
      Vector3 {100.0, 0.0, 10.0}, Quaternion::Identity()},
    .mobility = mobility_e::static_body,
  }});
  auto snapshot = std::make_shared<SceneSnapshot>(scene_snapshot_config_t {
    .frame = FrameId {7},
    .bodies = std::move(bodies),
  });
  problem.scene = SceneView {
    snapshot, {EntityId {0}, EntityId {1}, EntityId {2}}};
  auto surface = std::make_shared<sceneid_surface_t>(
    *problem.stones[1].surface);
  surface->points_surface.resize(3, 4);
  surface->points_surface.col(0) = Vector3 {0.0, 0.0, 0.0};
  surface->points_surface.col(1) = Vector3 {0.2, 0.0, 0.0};
  surface->points_surface.col(2) = Vector3 {0.0, 0.2, 0.0};
  surface->points_surface.col(3) = Vector3 {0.2, 0.2, 0.1};
  problem.stones[1].surface = surface;
  pose_t const frame_from_surface = compose(
    problem.scene.body(EntityId {2}).frameFromBody(),
    surface->body_from_surface);
  problem.observation.points.resize(3, 4);
  for (Eigen::Index i = 0; i < 4; ++i) {
    problem.observation.points.col(i) = transform_point(
      frame_from_surface, surface->points_surface.col(i));
  }
  return problem;
}

void check_cpu() {
  sceneid_problem_t problem = make_problem();
  sceneid_config_t config;
  config.scan_sigma = 0.1;
  config.huber_delta = 1.0;
  config.outlier_cutoff = 0.2;
  config.reference_scan_points = 2;
  auto scan = evaluate_sceneid_scan(problem, config);
  near(scan.loss, 0.75);
  require(scan.matches.size() == 4);
  require(scan.matches[0].entity == EntityId {1});
  require(scan.matches[1].sample_index == 1);
  require(scan.matches[2].entity == EntityId {2});
  require(!scan.matches[3].entity.valid());
  require(scan.stones[0].inliers == 2);
  require(scan.stones[1].inliers == 1);
  near(scan.stones[0].rmse, 0.0);

  std::vector<pose_t> poses {
    problem.scene.body(EntityId {1}).frameFromBody(),
    problem.scene.body(EntityId {2}).frameFromBody(),
  };
  poses[1].position.x() += 0.1;
  near(evaluate_sceneid_scan(problem, config, poses).loss, 1.0);

  auto gaps = screen_sceneid_gaps(problem, config);
  require(gaps.nonpenetrating);
  poses[1].position.z() = 0.2;
  gaps = screen_sceneid_gaps(problem, config, poses);
  require(!gaps.nonpenetrating);
  require(gaps.worst_gap < -0.05);

  problem.observation.frame = FrameId {8};
  bool rejected = false;
  try {
    (void) evaluate_sceneid_scan(problem, config);
  } catch (std::invalid_argument const&) {
    rejected = true;
  }
  require(rejected);

  problem.observation.frame = FrameId {7};
  problem.stones.pop_back();
  problem.placed = EntityId {1};
  rejected = false;
  try {
    (void) evaluate_sceneid_scan(problem, config);
  } catch (std::invalid_argument const&) {
    rejected = true;
  }
  require(rejected);
}

void check_tilted_plane() {
  sceneid_problem_t problem = make_problem();
  std::vector<BodyInstance> bodies;
  for (std::size_t i = 0; i < problem.scene.snapshot().bodyCount(); ++i) {
    BodyInstance body = problem.scene.snapshot().body(i);
    if (body.id() == EntityId {0}) {
      body.setFrameFromBody(pose_t {
        Vector3::Zero(),
        Quaternion {Eigen::AngleAxisd {0.5, Vector3::UnitX()}},
      });
    }
    bodies.push_back(std::move(body));
  }
  auto snapshot = std::make_shared<SceneSnapshot>(scene_snapshot_config_t {
    .frame = FrameId {7},
    .bodies = std::move(bodies),
  });
  problem.scene = SceneView {
    snapshot, {EntityId {0}, EntityId {1}, EntityId {2}}};
  std::vector<pose_t> poses {
    problem.scene.body(EntityId {1}).frameFromBody(),
    problem.scene.body(EntityId {2}).frameFromBody(),
  };
  poses[0].position.z() = 1.0;
  poses[1].position.z() = 1.0;
  require(screen_sceneid_gaps(problem, sceneid_config_t {}, poses).nonpenetrating);
  poses[1].position.z() = 0.1;
  require(!screen_sceneid_gaps(problem, sceneid_config_t {}, poses).nonpenetrating);
}

void check_icp_proximal() {
  sceneid_problem_t problem = make_problem();
  sceneid_config_t config;
  config.scan_sigma = 0.1;
  config.outlier_cutoff = 0.2;
  config.reference_scan_points = 2.0;
  config.icp_stationarity_tolerance = 1e-4;
  Scalar rho = 10.0;
  problem.observation.points(0, 2) += 0.04;
  std::vector<pose_t> seed {
    problem.scene.body(EntityId {1}).frameFromBody(),
    problem.scene.body(EntityId {2}).frameFromBody(),
  };
  std::vector<Vector6> zero(2, Vector6::Zero());
  Scalar const original = evaluate_sceneid_scan(problem, config).loss;
  auto prox = solve_sceneid_icp_proximal(
    problem, config, seed, seed, zero, rho, zero);
  require(prox.status == sceneid_icp_status_e::converged);
  require(prox.accepted_steps > 0);
  require(prox.poses[1].position.x() > seed[1].position.x());
  require(prox.scan.loss < original);
  require(prox.objective < original);

  auto identified = SceneIdentifier {config}.solve(problem);
  require(identified.snapshot == nullptr);
  require(identified.entities.size() == 2);
  require(identified.proposed_poses.size() == 2);
  near(identified.proposed_scan.loss,
       evaluate_sceneid_scan(problem, config, identified.proposed_poses).loss);

  // An unseen stone has no scan gradient; its ICP copy follows the
  // multiplier's unconstrained proximal target.
  problem.observation.points.conservativeResize(3, 2);
  Scalar const target = 0.03;
  std::vector<Vector6> multiplier = zero;
  multiplier[1].x() = -rho * target /
                      (config.pose_length_scale * config.pose_length_scale);
  prox = solve_sceneid_icp_proximal(
    problem, config, seed, seed, multiplier, rho, zero);
  require(prox.status == sceneid_icp_status_e::converged);
  near(prox.coordinates[1].x(), target, 1e-7);
  near(prox.coordinates[1].tail<3>().norm(), 0.0, 1e-7);
  require(prox.scan.stones[1].inliers == 0);

  // The derivative must use the fixed body-frame rotation chart even when
  // the seed is already rotated.
  problem = make_problem();
  config.outlier_cutoff = 0.3;
  rho = 0.01;
  seed[0].orientation = Quaternion {
    Eigen::AngleAxisd {0.35, Vector3::UnitZ()}};
  Scalar const rotated_loss = evaluate_sceneid_scan(problem, config, seed).loss;
  prox = solve_sceneid_icp_proximal(
    problem, config, seed, seed, zero, rho, zero);
  require(prox.status == sceneid_icp_status_e::converged);
  require(prox.scan.loss < rotated_loss);
  require(prox.poses[0].orientation.angularDistance(Quaternion::Identity()) <
          seed[0].orientation.angularDistance(Quaternion::Identity()));

  // An exact duplicate model sample leaves the active branch ambiguous at
  // stationarity, so the proximal solve must not certify convergence.
  problem = make_problem();
  auto duplicate = std::make_shared<sceneid_surface_t>(*problem.stones[0].surface);
  duplicate->points_surface.conservativeResize(3, 3);
  duplicate->points_surface.col(2) = duplicate->points_surface.col(0);
  problem.stones[0].surface = duplicate;
  seed[0] = problem.scene.body(EntityId {1}).frameFromBody();
  rho = 1.0;
  prox = solve_sceneid_icp_proximal(
    problem, config, seed, seed, zero, rho, zero);
  require(prox.status == sceneid_icp_status_e::stagnated);
  require(prox.ambiguous_matches);

  problem = make_problem();
  problem.observation.points.col(2) = Vector3 {20, 0, 0};
  require(SceneIdentifier {config}.solve(problem).status ==
          sceneid_status_e::insufficient_observation);

  problem.observation.frame = FrameId {8};
  require(SceneIdentifier {config}.solve(problem).status ==
          sceneid_status_e::invalid_problem);
}

void check_manifold_consensus() {
  pose_t x {
    Vector3 {0.03, -0.02, 0.01},
    Quaternion {Eigen::AngleAxisd {0.85, Vector3::UnitX()}},
  };
  pose_t z {
    Vector3 {-0.01, 0.03, 0.02},
    Quaternion {Eigen::AngleAxisd {0.9, Vector3::UnitY()}},
  };
  Vector6 const residual = sceneid_detail::consensus_residual(x, z);
  Vector3 const chart_difference {0.85, -0.9, 0.0};
  require((residual.tail<3>() - chart_difference).norm() > 0.1);
  near(residual.head<3>().x(), 0.04);

  Quaternion const common {Eigen::AngleAxisd {0.6, Vector3::UnitZ()}};
  pose_t rotated_x = x;
  pose_t rotated_z = z;
  rotated_x.orientation = common * x.orientation;
  rotated_z.orientation = common * z.orientation;
  near((sceneid_detail::consensus_residual(rotated_x, rotated_z) -
        residual).norm(), 0.0);
  rotated_x.orientation.coeffs() *= -1.0;
  near((sceneid_detail::consensus_residual(rotated_x, rotated_z) -
        residual).norm(), 0.0);

  Matrix6 const metric = sceneid_detail::pose_metric(0.1);
  Vector6 multiplier = Vector6::Zero();
  multiplier.tail<3>() = Vector3 {0.4, -0.2, 0.1};
  Vector6 const covector = sceneid_detail::consensus_x_covector(
    x, z, multiplier, metric, 2.0);
  Scalar const h = 1e-6;
  for (int axis = 0; axis < 3; ++axis) {
    Vector3 increment = Vector3::Zero();
    increment[axis] = h;
    pose_t plus = x;
    pose_t minus = x;
    plus.orientation = x.orientation * Quaternion {
      Eigen::AngleAxisd {h, increment.normalized()}};
    minus.orientation = x.orientation * Quaternion {
      Eigen::AngleAxisd {-h, increment.normalized()}};
    Scalar const derivative =
      (sceneid_detail::consensus_cost(plus, z, multiplier, metric, 2.0) -
       sceneid_detail::consensus_cost(minus, z, multiplier, metric, 2.0)) /
      (2.0 * h);
    near(derivative, covector[axis + 3], 1e-6);
  }
  Vector3 const phi {0.85, 0.0, 0.0};
  Matrix3 const jac = sceneid_detail::right_jacobian_inverse(
    residual.tail<3>()) * sceneid_detail::right_jacobian(phi);
  for (int axis = 0; axis < 3; ++axis) {
    Vector3 step = Vector3::Zero();
    step[axis] = h;
    pose_t plus = x;
    pose_t minus = x;
    plus.orientation = Quaternion {
      Eigen::AngleAxisd {(phi + step).norm(),
                          (phi + step).normalized()}};
    minus.orientation = Quaternion {
      Eigen::AngleAxisd {(phi - step).norm(),
                          (phi - step).normalized()}};
    Vector3 const derivative =
      (sceneid_detail::consensus_residual(plus, z).tail<3>() -
       sceneid_detail::consensus_residual(minus, z).tail<3>()) /
      (2.0 * h);
    near((derivative - jac.col(axis)).norm(), 0.0, 1e-6);
  }

  // The same covector enters the physical copy with the opposite sign at
  // consensus, as required by the equality constraint.
  pose_t identity;
  pose_t plus = identity;
  pose_t minus = identity;
  plus.orientation = Quaternion {Eigen::AngleAxisd {h, Vector3::UnitX()}};
  minus.orientation = Quaternion {Eigen::AngleAxisd {-h, Vector3::UnitX()}};
  Scalar const z_derivative =
    (sceneid_detail::consensus_cost(
       identity, plus, multiplier, metric, 2.0) -
     sceneid_detail::consensus_cost(
       identity, minus, multiplier, metric, 2.0)) /
    (2.0 * h);
  near(z_derivative, -multiplier[3], 1e-8);
}

void check_consensus_and_snapshot() {
  sceneid_problem_t problem = make_identifiable_problem();
  sceneid_config_t config;
  config.scan_sigma = 0.1;
  config.outlier_cutoff = 0.25;
  config.reference_scan_points = 4.0;
  auto result = SceneIdentifier {config}.solve(problem);
  require(result.status == sceneid_status_e::identified);
  require(result.consensus.converged);
  // The penalty is the geometric mean of the average scan and prior
  // stiffness per stone in the metric's scaled coordinates.
  std::vector<pose_t> const seed {
    problem.scene.body(EntityId {1}).frameFromBody(),
    problem.scene.body(EntityId {2}).frameFromBody(),
  };
  auto const information = sceneid_detail::scan_information(
    problem, config, seed, evaluate_sceneid_scan(problem, config));
  auto prior_stiffness = [&](Scalar sigma_t, Scalar sigma_r) {
    return (3.0 * config.pose_length_scale * config.pose_length_scale /
              (sigma_t * sigma_t) + 3.0 / (sigma_r * sigma_r)) / 6.0;
  };
  // A stone the scan constrains less than its prior carries the occluded
  // prior scales; stone 1 has no scan points at all.
  Scalar const visible_prior =
    prior_stiffness(config.translation_sigma, config.rotation_sigma);
  Scalar const occluded_prior = prior_stiffness(
    config.occluded_translation_sigma, config.occluded_rotation_sigma);
  require(information[0].trace() == 0.0);
  Scalar scan_stiffness = 0.0;
  Scalar prior_mean = 0.0;
  for (std::size_t i = 0; i < 2; ++i) {
    bool const occluded = information[i].trace() / 6.0 < visible_prior;
    require(result.evidence[i].occluded == occluded);
    scan_stiffness += information[i].trace() / 12.0;
    prior_mean += 0.5 * (occluded ? occluded_prior : visible_prior);
  }
  require(result.evidence[0].occluded);
  require(scan_stiffness > 0.0);
  near(result.consensus.penalty, std::sqrt(scan_stiffness * prior_mean),
       1e-9 * result.consensus.penalty);

  // A stone's own prior scales override the configuration's.
  sceneid_problem_t overridden = problem;
  for (auto& stone : overridden.stones) {
    stone.translation_sigma = 0.5 * config.translation_sigma;
    stone.rotation_sigma = 0.5 * config.rotation_sigma;
  }
  auto const tighter = SceneIdentifier {config}.solve(overridden);
  near(tighter.consensus.penalty,
       std::sqrt(scan_stiffness * prior_stiffness(
         0.5 * config.translation_sigma, 0.5 * config.rotation_sigma)),
       1e-9 * tighter.consensus.penalty);

  // Profiles change the prior scales and round budget, not the scan or
  // metric scales.
  sceneid_config_t const tabletop = sceneid_tabletop_config();
  sceneid_config_t const excavator = sceneid_excavator_config();
  near(tabletop.translation_sigma, sceneid_config_t {}.translation_sigma);
  near(tabletop.rotation_sigma, sceneid_config_t {}.rotation_sigma);
  require(excavator.translation_sigma > tabletop.translation_sigma);
  near(excavator.scan_sigma, tabletop.scan_sigma);
  near(excavator.pose_length_scale, tabletop.pose_length_scale);
  require(result.consensus.multiplier.size() == 2);
  require(result.consensus.iterations > 0);
  require(result.snapshot != nullptr);
  require(result.snapshot->bodyCount() == problem.scene.snapshot().bodyCount());
  require(result.snapshot->frame() == problem.scene.frame());
  require(result.gap_screen.nonpenetrating);
  require(result.support_warning);
  near(result.max_normalized_wrench, 1.0, 1e-8);
  require(result.placed_evidence.inliers == 4);
  require(result.evidence.size() == 2);
  require(result.evidence[0].prior_carried);
  require(!result.evidence[1].prior_carried);
  require(result.placed_evidence.min_information >=
          config.min_placed_information);
  near(result.placed_evidence.initial_coverage, 1.0);
  near(result.consensus.primal_residual, 0.0, 1e-6);
  near(result.consensus.dual_residual, 0.0, 1e-6);
  require(result.snapshot->body(EntityId {2}).mobility() ==
          mobility_e::dynamic);
  near(result.snapshot->body(EntityId {2}).motion().linear.norm(), 0.0);
  near(problem.scene.snapshot().body(EntityId {2}).motion().linear.x(), 1.0);
  near(result.snapshot->body(EntityId {3}).frameFromBody().position.x(),
       100.0);
  require(result.snapshot->body(EntityId {3}).mobility() ==
          mobility_e::static_body);
  near(result.snapshot->body(EntityId {1}).frameFromBody().position.x(), 0.0);

  // A single model point cannot qualify a six-dimensional placed-stone pose.
  auto insufficient = SceneIdentifier {config}.solve(make_problem());
  require(insufficient.status == sceneid_status_e::insufficient_observation);
  require(insufficient.snapshot == nullptr);

  problem.observation.points.col(3) += Vector3 {20.0, 0.0, 0.0};
  config.max_mean_scan_cost = 0.01;
  auto poor = SceneIdentifier {config}.solve(problem);
  require(poor.status == sceneid_status_e::poor_fit);
  require(poor.snapshot == nullptr);

  problem = make_identifiable_problem();
  config.max_mean_scan_cost = 2.0;
  problem.observation.points.row(0).array() += 0.03;
  auto shifted = SceneIdentifier {config}.solve(problem);
  require(shifted.status == sceneid_status_e::identified);
  require(shifted.consensus.iterations > 1);
  require(shifted.consensus.primal_residual <=
          config.consensus_primal_tolerance);
  require(shifted.consensus.dual_residual <=
          config.consensus_dual_tolerance);
  require(shifted.consensus.multiplier[1].norm() > 0.0);
  require(shifted.snapshot->body(EntityId {2}).frameFromBody().position.x() >
          problem.scene.body(EntityId {2}).frameFromBody().position.x());
  // An unfinished ICP solve is an inexact proximal step, not a failure;
  // convergence is claimed only after a converged one.
  config.icp_max_iterations = 1;
  config.consensus_max_iterations = 200;
  auto inexact = SceneIdentifier {config}.solve(problem);
  require(inexact.status == sceneid_status_e::identified);
  require(inexact.icp.status == sceneid_icp_status_e::converged);
  require(inexact.consensus.iterations > shifted.consensus.iterations);
  config.icp_max_iterations = 50;

  config.consensus_max_iterations = 1;
  auto limited = SceneIdentifier {config}.solve(problem);
  require(limited.status == sceneid_status_e::iteration_limit);
  require(limited.consensus.iterations == 1);
  require(limited.snapshot == nullptr);
  require(limited.gap_screen.nonpenetrating);

  problem = make_identifiable_problem();
  std::vector<BodyInstance> bodies;
  for (std::size_t i = 0; i < problem.scene.snapshot().bodyCount(); ++i) {
    BodyInstance body = problem.scene.snapshot().body(i);
    if (body.id() == EntityId {3}) {
      body.setFrameFromBody(pose_t {
        Vector3 {2.0, 0.0, 0.5}, Quaternion::Identity()});
    }
    bodies.push_back(std::move(body));
  }
  auto snapshot = std::make_shared<SceneSnapshot>(scene_snapshot_config_t {
    .frame = FrameId {7},
    .bodies = std::move(bodies),
  });
  problem.scene = SceneView {
    snapshot, {EntityId {0}, EntityId {1}, EntityId {2}}};
  require(SceneIdentifier {sceneid_config_t {}}.solve(problem).status ==
          sceneid_status_e::invalid_problem);
}

void check_physical_proximal() {
  sceneid_problem_t problem = make_problem();
  sceneid_config_t config;
  config.scan_sigma = 0.1;
  config.outlier_cutoff = 0.2;
  config.reference_scan_points = 2.0;
  config.physical_stationarity_tolerance = 1e-3;
  std::vector<pose_t> seed {
    problem.scene.body(EntityId {1}).frameFromBody(),
    problem.scene.body(EntityId {2}).frameFromBody(),
  };
  std::vector<Vector6> zero(2, Vector6::Zero());
  auto physical = solve_sceneid_physical_proximal(
    problem, config, seed, seed, zero, 10.0, zero);
  require(physical.status == sceneid_physical_status_e::converged);
  require(physical.gaps.nonpenetrating);
  require(physical.force_solver.converged);
  require(physical.net_wrench.size() == 2);
  near(physical.net_wrench[0].z(), -9.81, 1e-8);

  config.contact_band = 0.15;
  physical = solve_sceneid_physical_proximal(
    problem, config, seed, seed, zero, 10.0, zero);
  require(physical.force_solver.converged);
  require(!physical.contact_forces.empty());
  for (auto const& contact : physical.contact_forces) {
    require(contact.force.allFinite());
    require(contact.gap >= -config.penetration_tolerance);
  }
  require(std::abs(physical.net_wrench[0].z()) < 9.81);
  config.contact_band = 0.05;

  zero[1].z() = -0.3;
  physical = solve_sceneid_physical_proximal(
    problem, config, seed, seed, zero, 10.0, zero);
  require(physical.restoration_iterations > 0);
  require(physical.gaps.nonpenetrating);
  require(physical.poses[1].position.z() > 0.39);
  require(physical.status == sceneid_physical_status_e::converged ||
          physical.status == sceneid_physical_status_e::iteration_limit);
}

void check_joint_restoration() {
  sceneid_problem_t problem = make_problem();
  std::vector<BodyInstance> bodies;
  for (std::size_t i = 0; i < problem.scene.snapshot().bodyCount(); ++i) {
    BodyInstance body = problem.scene.snapshot().body(i);
    if (body.id() == EntityId {2}) {
      body.setFrameFromBody(pose_t {
        Vector3 {0.7, 0.0, 0.5}, Quaternion::Identity()});
    }
    bodies.push_back(std::move(body));
  }
  auto snapshot = std::make_shared<SceneSnapshot>(scene_snapshot_config_t {
    .frame = FrameId {7},
    .bodies = std::move(bodies),
  });
  problem.scene = SceneView {
    snapshot, {EntityId {0}, EntityId {1}, EntityId {2}}};
  std::vector<pose_t> seed {
    problem.scene.body(EntityId {1}).frameFromBody(),
    problem.scene.body(EntityId {2}).frameFromBody(),
  };
  std::vector<Vector6> zero(2, Vector6::Zero());
  sceneid_config_t config;
  config.physical_stationarity_tolerance = 1e-3;
  auto result = solve_sceneid_physical_proximal(
    problem, config, seed, seed, zero, 10.0, zero);
  require(result.restoration_iterations > 0);
  require(result.gaps.nonpenetrating);
  require(result.poses[0].position.x() < seed[0].position.x());
  require(result.poses[1].position.x() > seed[1].position.x());
}

void check_gravity_wrench() {
  sceneid_problem_t problem = make_problem();
  auto offset_model = make_stone_model(Vector3 {0.1, 0.0, 0.0});
  std::vector<BodyInstance> bodies;
  for (std::size_t i = 0; i < problem.scene.snapshot().bodyCount(); ++i) {
    BodyInstance body = problem.scene.snapshot().body(i);
    if (body.id() == EntityId {1}) {
      body = BodyInstance {body_instance_config_t {
        .id = EntityId {1},
        .model = offset_model,
        .frame_from_body = body.frameFromBody(),
      }};
    }
    bodies.push_back(std::move(body));
  }
  auto snapshot = std::make_shared<SceneSnapshot>(scene_snapshot_config_t {
    .frame = FrameId {7},
    .bodies = std::move(bodies),
  });
  problem.scene = SceneView {
    snapshot, {EntityId {0}, EntityId {1}, EntityId {2}}};
  std::vector<pose_t> seed {
    snapshot->body(EntityId {1}).frameFromBody(),
    snapshot->body(EntityId {2}).frameFromBody(),
  };
  std::vector<Vector6> zero(2, Vector6::Zero());
  sceneid_config_t config;
  config.gravity = Vector3 {0.0, -9.81, 0.0};
  config.equilibrium_weight = 0.0;
  auto result = solve_sceneid_physical_proximal(
    problem, config, seed, seed, zero, 10.0, zero);
  require(result.status == sceneid_physical_status_e::converged);
  near(result.net_wrench[0].y(), -9.81);
  near(result.net_wrench[0][5], -0.981);
}

// The envelope gradient must match central differences of the re-solved
// force cost while the contact set is fixed.
void check_physical_gradient() {
  sceneid_problem_t problem = make_problem();
  auto offset_model = make_stone_model(Vector3 {0.05, -0.03, 0.02});
  std::vector<BodyInstance> bodies;
  for (std::size_t i = 0; i < problem.scene.snapshot().bodyCount(); ++i) {
    BodyInstance body = problem.scene.snapshot().body(i);
    if (body.id() == EntityId {1}) {
      body.setFrameFromBody(pose_t {
        Vector3 {0.0, 0.0, 0.43},
        Quaternion {Eigen::AngleAxisd {0.03, Vector3 {1, 0.5, 0}.normalized()}}});
    } else if (body.id() == EntityId {2}) {
      body = BodyInstance {body_instance_config_t {
        .id = EntityId {2},
        .model = offset_model,
        .frame_from_body = pose_t {
          Vector3 {0.2, 0.1, 1.33},
          Quaternion {Eigen::AngleAxisd {0.05, Vector3 {0.3, 1, 0.2}.normalized()}}},
      }};
    }
    bodies.push_back(std::move(body));
  }
  auto snapshot = std::make_shared<SceneSnapshot>(scene_snapshot_config_t {
    .frame = FrameId {7},
    .bodies = std::move(bodies),
  });
  problem.scene = SceneView {
    snapshot, {EntityId {0}, EntityId {1}, EntityId {2}}};
  std::vector<pose_t> const poses {
    snapshot->body(EntityId {1}).frameFromBody(),
    snapshot->body(EntityId {2}).frameFromBody(),
  };
  sceneid_config_t config;
  config.gravity = Vector3 {1.0, -2.0, -9.81};
  config.contact_band = 0.15;
  config.complementarity_gap = 0.01;
  config.force_solver.tol_abs = 1e-12;
  config.force_solver.tol_rel = 0.0;
  auto const base = sceneid_detail::evaluate_physical_force(
    problem, config, poses);
  require(base.converged);
  bool ramp = false;
  for (auto const& contact : base.contacts) {
    ramp |= contact.activity > 0.0 && contact.activity < 1.0 &&
            contact.force.norm() > 1e-3;
  }
  require(ramp);
  std::vector<Vector6> const zero(2, Vector6::Zero());
  for (std::size_t i = 0; i < 2; ++i) {
    for (int axis = 0; axis < 6; ++axis) {
      Scalar const h = 1e-6;
      std::vector<Vector6> plus = zero;
      std::vector<Vector6> minus = zero;
      plus[i][axis] = h;
      minus[i][axis] = -h;
      auto const above = sceneid_detail::evaluate_physical_force(
        problem, config, sceneid_detail::chart_poses(poses, plus));
      auto const below = sceneid_detail::evaluate_physical_force(
        problem, config, sceneid_detail::chart_poses(poses, minus));
      require(above.converged && below.converged);
      require(above.contacts.size() == base.contacts.size() &&
              below.contacts.size() == base.contacts.size());
      Scalar const fd = (above.cost - below.cost) / (2.0 * h);
      near(base.grad[i][axis], fd, 1e-5 * std::max(1.0, std::abs(fd)));
    }
  }

  pose_t const x {Vector3 {0.1, -0.2, 0.3},
    Quaternion {Eigen::AngleAxisd {0.4, Vector3 {1, 2, 3}.normalized()}}};
  pose_t const z {Vector3 {0.0, 0.1, 0.2},
    Quaternion {Eigen::AngleAxisd {0.7, Vector3 {-1, 0, 2}.normalized()}}};
  Vector6 multiplier;
  multiplier << 0.3, -0.1, 0.2, 0.5, -0.4, 0.1;
  Matrix6 const metric = sceneid_detail::pose_metric(0.1);
  Vector6 const covector = sceneid_detail::consensus_z_covector(
    x, z, multiplier, metric, 2.0);
  for (int axis = 0; axis < 6; ++axis) {
    Scalar const h = 1e-6;
    Vector6 step = Vector6::Zero();
    step[axis] = h;
    std::vector<pose_t> const seed {z};
    auto const above = sceneid_detail::chart_poses(
      seed, std::vector<Vector6> {step});
    auto const below = sceneid_detail::chart_poses(
      seed, std::vector<Vector6> {-step});
    Scalar const fd = (sceneid_detail::consensus_cost(
                         x, above[0], multiplier, metric, 2.0) -
                       sceneid_detail::consensus_cost(
                         x, below[0], multiplier, metric, 2.0)) / (2.0 * h);
    near(covector[axis], fd, 1e-6 * std::max(1.0, std::abs(fd)));
  }
}

#ifdef STACKING_CORE_SCENEID_TEST_CUDA
void check_cuda() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    throw 77;
  }
  sceneid_problem_t const problem = make_problem();
  sceneid_config_t config;
  config.scan_sigma = 0.1;
  config.huber_delta = 1.0;
  config.outlier_cutoff = 0.2;
  config.reference_scan_points = 2;
  auto cpu = evaluate_sceneid_scan(problem, config);
  auto gpu = evaluate_sceneid_scan_cuda(problem, config);
  near(gpu.loss, cpu.loss);
  require(gpu.matches.size() == cpu.matches.size());
  for (std::size_t i = 0; i < cpu.matches.size(); ++i) {
    require(gpu.matches[i].entity == cpu.matches[i].entity);
    require(gpu.matches[i].sample_index == cpu.matches[i].sample_index);
    if (cpu.matches[i].entity.valid()) {
      near(gpu.matches[i].distance, cpu.matches[i].distance);
    } else {
      require(std::isinf(gpu.matches[i].distance));
    }
  }
  SceneIdCudaScan resident(problem, config);
  near(resident.evaluate().loss, cpu.loss);
  std::vector<pose_t> moved;
  for (auto const& stone : problem.stones) {
    moved.push_back(problem.scene.body(stone.entity).frameFromBody());
  }
  moved[0].position.x() += 0.05;
  auto moved_cpu = evaluate_sceneid_scan(problem, config, moved);
  auto moved_gpu = resident.evaluate(moved);
  near(moved_gpu.loss, moved_cpu.loss);
  for (std::size_t i = 0; i < moved_cpu.matches.size(); ++i) {
    require(moved_gpu.matches[i].entity == moved_cpu.matches[i].entity);
    require(moved_gpu.matches[i].sample_index == moved_cpu.matches[i].sample_index);
  }
  auto identifiable = make_identifiable_problem();
  config.outlier_cutoff = 0.25;
  config.reference_scan_points = 4;
  SceneIdCudaScan iterative(identifiable, config);
  auto gpu_result = iterative.solve();
  auto cpu_result = SceneIdentifier(config).solve(identifiable);
  require(gpu_result.status == cpu_result.status);
  require(gpu_result.status == sceneid_status_e::identified);
  for (std::size_t i = 0; i < cpu_result.proposed_poses.size(); ++i) {
    near((gpu_result.proposed_poses[i].position -
          cpu_result.proposed_poses[i].position).norm(), 0.0, 1e-6);
  }
}
#endif

void check_progress_logging() {
  auto problem = make_identifiable_problem();
  sceneid_config_t config;
  config.outlier_cutoff = 0.25;
  config.reference_scan_points = 4;
  auto run = [&](bool verbose) {
    config.verbose = verbose;
    std::ostringstream stream;
    auto* previous = std::cerr.rdbuf(stream.rdbuf());
    sceneid_result_t result;
    try {
      result = SceneIdentifier(config).solve(problem);
    } catch (...) {
      std::cerr.rdbuf(previous);
      throw;
    }
    std::cerr.rdbuf(previous);
    return std::make_pair(std::move(result), stream.str());
  };
  auto const quiet = run(false);
  auto const logged = run(true);
  require(quiet.second.empty());
  require(logged.second.find("[sceneid][solve] begin") != std::string::npos);
  require(logged.second.find("[sceneid][icp] iteration=") != std::string::npos);
  require(logged.second.find("[sceneid][physical] begin") != std::string::npos);
  require(logged.second.find("[sceneid][solve] end status=identified") != std::string::npos);
  require(quiet.first.status == logged.first.status);
  near(quiet.first.proposed_scan.loss, logged.first.proposed_scan.loss);
  require(quiet.first.proposed_poses.size() == logged.first.proposed_poses.size());
  for (std::size_t i = 0; i < quiet.first.proposed_poses.size(); ++i) {
    near((quiet.first.proposed_poses[i].position - logged.first.proposed_poses[i].position).norm(), 0.0);
    near(quiet.first.proposed_poses[i].orientation.angularDistance(logged.first.proposed_poses[i].orientation), 0.0);
  }
}

} // namespace

int main() {
  check_progress_logging();
  check_cpu();
  check_tilted_plane();
  check_icp_proximal();
  check_manifold_consensus();
  check_consensus_and_snapshot();
  check_physical_proximal();
  check_joint_restoration();
  check_gravity_wrench();
  check_physical_gradient();
#ifdef STACKING_CORE_SCENEID_TEST_CUDA
  try {
    check_cuda();
  } catch (int code) {
    return code;
  }
#endif
}
