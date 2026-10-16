#pragma once

#include <stacking_core/collision/types.hpp>
#include <stacking_core/contact_force/cone_qp.hpp>
#include <stacking_core/scene/view.hpp>

#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace stacking_core {

// Visual samples are independent of the DSF collision model. The transform
// maps points_surface into the body's frame.
struct sceneid_surface_t {
  pose_t body_from_surface;
  Matrix3X points_surface;
};

// Pose prior scales left unset use the configuration's. Set them when the
// prior's provenance is known, for example a pose from an earlier
// identification.
struct sceneid_stone_t {
  EntityId entity;
  std::shared_ptr<sceneid_surface_t const> surface;
  std::optional<Scalar> translation_sigma;
  std::optional<Scalar> rotation_sigma;
};

struct sceneid_observation_t {
  FrameId frame;
  Matrix3X points; // 3 x N, in the scene frame
};

struct sceneid_problem_t {
  SceneView scene;
  sceneid_observation_t observation;
  geometry_instance_id_t ground;
  EntityId placed;
  std::vector<sceneid_stone_t> stones;
};

struct sceneid_config_t {
  // Pose prior scales of the placement and settling error.
  Scalar translation_sigma = 0.02;
  Scalar rotation_sigma = 0.2;
  // Prior scales of a stone the scan constrains less than its prior at the
  // seed. Holding such stones closer keeps them from drifting for many
  // rounds under physics alone.
  Scalar occluded_translation_sigma = 0.02;
  Scalar occluded_rotation_sigma = 0.1;
  Scalar scan_sigma = 0.005;
  Scalar huber_delta = 1.5; // Dimensionless after division by scan_sigma.
  Scalar outlier_cutoff = 0.025;
  Scalar reference_scan_points = 1000.0;
  Scalar penetration_tolerance = 1e-4;
  Scalar pose_length_scale = 0.1;
  Scalar icp_trust_radius = 0.5;
  Scalar icp_stationarity_tolerance = 1e-5;
  std::size_t icp_max_iterations = 50;
  Vector3 gravity = Vector3 {0.0, 0.0, -9.81};
  Scalar equilibrium_weight = 1.0;
  Scalar complementarity_weight = 1.0;
  Scalar force_regularization = 1e-3;
  Scalar contact_band = 0.05;
  Scalar complementarity_gap = 1e-3;
  Scalar physical_trust_radius = 0.2;
  Scalar physical_stationarity_tolerance = 1e-4;
  std::size_t physical_max_iterations = 40;
  // Cold graph ADMM solves can need thousands of iterations.
  contact_force_config_t force_solver {.max_iters = 20000};
  std::size_t consensus_max_iterations = 30;
  Scalar consensus_primal_tolerance = 1e-3;
  Scalar consensus_dual_tolerance = 1e-3;
  std::size_t min_placed_inliers = 3;
  Scalar min_placed_information = 1e-3;
  Scalar max_placed_rmse_sigma = 2.0;
  // Mean scan cost per observed point, so the gate does not grow with the
  // point count. Equals the scan loss when there are reference_scan_points.
  Scalar max_mean_scan_cost = 2.0;
  bool verbose = false; // Flushed native progress on stderr; no solver changes.
};

// An invalid entity denotes the fixed-cost outlier branch.
struct sceneid_scan_match_t {
  EntityId entity;
  std::size_t sample_index = std::numeric_limits<std::size_t>::max();
  Scalar distance = std::numeric_limits<Scalar>::infinity();
};

struct sceneid_stone_fit_t {
  EntityId entity;
  std::size_t inliers = 0;
  Scalar rmse = std::numeric_limits<Scalar>::quiet_NaN();
};

struct sceneid_scan_evaluation_t {
  Scalar loss = 0.0;
  std::vector<sceneid_scan_match_t> matches;
  std::vector<sceneid_stone_fit_t> stones;
};

// This is a diagnostic screen, not a certified collision query. The current
// narrow phase does not report convergence of its contact-direction search.
struct sceneid_gap_evaluation_t {
  bool nonpenetrating = false;
  Scalar worst_gap = std::numeric_limits<Scalar>::infinity();
  std::vector<contact_feature_t> contacts;
};

struct sceneid_evaluation_t {
  sceneid_scan_evaluation_t scan;
  sceneid_gap_evaluation_t gaps;
};

enum class sceneid_icp_status_e {
  converged,
  stagnated,
  iteration_limit,
  numerical_failure,
};

// Coordinates use scene-frame translation and right body-frame rotation about
// chart_seed. The other poses, multiplier and initial are in stones order.
struct sceneid_icp_prox_result_t {
  sceneid_icp_status_e status = sceneid_icp_status_e::numerical_failure;
  std::vector<Vector6> coordinates;
  std::vector<pose_t> poses;
  sceneid_scan_evaluation_t scan;
  Scalar objective = std::numeric_limits<Scalar>::infinity();
  Scalar stationarity = std::numeric_limits<Scalar>::infinity();
  Scalar step_norm = 0.0;
  std::size_t iterations = 0;
  std::size_t accepted_steps = 0;
  bool ambiguous_matches = false;
};

enum class sceneid_physical_status_e {
  converged,
  infeasible,
  stagnated,
  force_failure,
  iteration_limit,
  numerical_failure,
};

struct sceneid_force_contact_t {
  collision_pair_t pair;
  Scalar gap = 0.0;
  Scalar activity = 0.0;
  Vector3 force = Vector3::Zero(); // World-frame force on pair.second.
};

struct sceneid_physical_prox_result_t {
  sceneid_physical_status_e status =
    sceneid_physical_status_e::numerical_failure;
  std::vector<Vector6> coordinates;
  std::vector<pose_t> poses;
  sceneid_gap_evaluation_t gaps;
  std::vector<sceneid_force_contact_t> contact_forces;
  std::vector<Vector6> net_wrench; // In stones order, gravity included.
  contact_force_stats_t force_solver;
  Scalar prior_cost = std::numeric_limits<Scalar>::infinity();
  Scalar force_cost = std::numeric_limits<Scalar>::infinity();
  Scalar objective = std::numeric_limits<Scalar>::infinity();
  Scalar stationarity = std::numeric_limits<Scalar>::infinity();
  Scalar step_norm = 0.0;
  std::size_t restoration_iterations = 0;
  std::size_t iterations = 0;
  std::size_t accepted_steps = 0;
};

enum class sceneid_status_e {
  identified,
  icp_ready,
  physical_ready,
  invalid_problem,
  insufficient_observation,
  physically_infeasible,
  poor_fit,
  icp_stagnated,
  physical_stagnated,
  iteration_limit,
  numerical_failure,
};

struct sceneid_consensus_t {
  std::size_t iterations = 0;
  Scalar primal_residual = std::numeric_limits<Scalar>::infinity();
  Scalar dual_residual = std::numeric_limits<Scalar>::infinity();
  // Stones order, in the dual of scene translation and body rotation.
  std::vector<Vector6> multiplier;
  // Penalty set from the scan and prior stiffness at the chart seed.
  Scalar penalty = 0.0;
  bool converged = false;
};

struct sceneid_evidence_t {
  EntityId entity;
  std::size_t inliers = 0;
  Scalar rmse = std::numeric_limits<Scalar>::quiet_NaN();
  Scalar min_information = 0.0;
  Scalar initial_coverage = std::numeric_limits<Scalar>::quiet_NaN();
  Scalar translation_change = 0.0;
  Scalar rotation_change = 0.0;
  bool prior_carried = true;
  bool occluded = false; // Carried the occluded prior scales.
};

struct sceneid_result_t {
  sceneid_status_e status = sceneid_status_e::invalid_problem;
  std::vector<EntityId> entities;
  std::vector<pose_t> proposed_poses;
  sceneid_scan_evaluation_t proposed_scan;
  sceneid_icp_prox_result_t icp;
  sceneid_physical_prox_result_t physical;
  sceneid_gap_evaluation_t gap_screen;
  sceneid_consensus_t consensus;
  std::vector<sceneid_evidence_t> evidence;
  sceneid_evidence_t placed_evidence;
  Scalar max_normalized_wrench = 0.0;
  Scalar max_separated_force = 0.0;
  bool support_warning = false;
  // Present only after consensus, fit, evidence and numerical gap gates pass.
  std::shared_ptr<SceneSnapshot const> snapshot;
};

} // namespace stacking_core
