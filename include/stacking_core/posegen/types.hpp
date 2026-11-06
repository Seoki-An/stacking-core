#pragma once

#include <stacking_core/scene/view.hpp>

#include <array>
#include <optional>
#include <cstddef>
#include <map>
#include <vector>

namespace stacking_core {

struct posegen_trust_region_config_t {
  int max_iters = 100;
  Scalar eps = 0.1;
  Scalar delta_init = 0.125;
  Scalar delta_max = 1.0;
  Scalar delta_reduction_rate = 0.25;
  Scalar delta_expansion_rate = 2.0;
  Scalar delta_lower_thresh = 0.25;
  Scalar delta_upper_thresh = 0.75;
  Scalar improvement_thresh = 0.125;
  Scalar tol = 1e-8;
};

struct posegen_hausdorff_config_t {
  Scalar eps = 1e-3;
  int max_iters = 50;
  Scalar error_tol = 1e-10;
  Scalar radius_init = 10.0;
  Scalar radius_reduction_rate = 0.25;
  Scalar radius_expansion_rate = 3.0;
  Scalar gain_ratio_lower_thresh = 0.05;
  Scalar gain_ratio_upper_thresh = 0.9;
  Scalar gain_ratio_max = 1e10;
};

struct posegen_objective_config_t {
  // Per physical contact: rho on ground, rho/2 on each body-pair copy.
  Scalar rho = 1e-2;
  Scalar narrow_phase_scene_tol = 5e-3;
  Scalar narrow_phase_candidate_tol = 0.10;
  Scalar eps_gap = 2e-2;
  Scalar eps_comp = 2e-2;
  Scalar eps_cone = 1e-2;
  Scalar eps_target = 5e-2;
  Scalar k_comp = 0.0;
  Matrix6 k_wrench = Matrix6::Identity();
  Scalar k_gap = 0.0;
  Scalar k_gap_c = 80.0;
  Scalar k_target = 1.0;
  // Geometric height preference: k_potential * gravity * z, independent of mass.
  Scalar k_potential = 0.2;
  Scalar k_xy = 0.0;
  Scalar k_box = 0.1;
  Scalar k_reg = 0.0;
  Scalar k_lower = 0.0;
  Scalar w_box = 1.0;
  // Optional fixed world-frame footprint bounds: xmin, xmax, ymin, ymax.
  // Otherwise use the initial-position-centered square of width w_box.
  std::optional<std::array<Scalar, 4>> box_bounds;
  Scalar gravity = 9.81;
  Scalar ground_height = 0.0;
  // Robustness to disturbances on the candidate. Four extra load cases push
  // it horizontally by +-robust_load times its weight along x and y, which is
  // the load of a base tilted by atan(robust_load). Each case solves its own
  // contact forces throughout the contact component. k_robust in [0, 1] is
  // the share of the force costs (c_feq + c_comp + c_reg) given to the cases:
  // the objective uses (1 - k_robust) * nominal + k_robust * case mean, so the
  // force terms keep their weight against the other terms. 0 disables them.
  Scalar k_robust = 0.0;
  Scalar robust_load = 0.1;
};

// Which solver handles the contact-force subproblem. The graph solver is the
// default; the interior-point and augmented Lagrangian solvers exist so they
// can be compared on the same problem, and consume the same iteration limit
// and tolerances.
enum class posegen_force_solver_e {
  graph_admm,
  interior_point,
  augmented_lagrangian,
};

struct posegen_force_solver_config_t {
  posegen_force_solver_e method = posegen_force_solver_e::graph_admm;
  int max_iters = 1000;
  Scalar beta_consensus = 1.0;
  Scalar beta_contact = 1.0;
  int beta_update_interval = 20;
  Scalar tol_abs = 1e-4;
  Scalar tol_rel = 1e-5;
};

struct posegen_config_t {
  posegen_trust_region_config_t trust_region;
  posegen_hausdorff_config_t hausdorff;
  posegen_objective_config_t objective;
  posegen_force_solver_config_t force_solver;
};

// Candidate, target, and boundary are roles of this solve. Every referenced
// body belongs to the same canonical scene and therefore shares one frame.
struct posegen_problem_t {
  SceneView scene;
  EntityId candidate;
  std::vector<EntityId> targets;
  std::vector<EntityId> boundaries;
};

struct posegen_force_solver_stats_t {
  int iters = 0;
  bool converged = true;
  Scalar primal_residual = 0.0;
  Scalar dual_residual = 0.0;
};

struct posegen_solver_stats_t {
  int iters = 0;
  int accepted_iters = 0;
  int objective_evals = 0;
  bool converged = true;
  Scalar grad_norm = 0.0;
  Scalar trust_region_radius = 0.0;
  int scene_graph_rebuilds = 0;
  int scene_graph_reuses = 0;
  posegen_force_solver_stats_t force_solver;
};

// Optional diagnostic trace. Counts include every evaluated trial, including
// rejected trials, rather than just the contacts in the returned optimum.
struct posegen_evaluation_profile_t {
  // Retained broad/middle-phase pairs at the candidate margin, including
  // background pairs. candidate_queries counts the DSF narrow-phase calls.
  std::size_t body_pairs = 0;
  std::size_t geometry_pairs = 0;
  std::size_t candidate_queries = 0;
  std::size_t force_nodes = 0;
  // Active force factors include separated contacts admitted by the margin,
  // and every candidate ground support. These are not final output contacts.
  std::size_t ground_contacts = 0;
  std::size_t pair_contacts = 0;
  std::size_t incidences = 0;
  std::size_t max_body_degree = 0;
  std::vector<std::size_t> body_degrees;
  posegen_force_solver_stats_t force_solver;
  bool accepted = false;
  double collision_seconds = 0.0;
  double graph_seconds = 0.0;
  double force_seconds = 0.0;
  // Inclusive of collision, graph assembly, force solve, and other terms.
  double evaluation_seconds = 0.0;
};

struct posegen_profile_t {
  std::size_t bodies = 0;
  std::vector<std::size_t> geometries_per_body;
  std::vector<std::size_t> nodes_per_dsf;
  // Cached background pair/contact counts, also reported on a reused scene.
  std::size_t scene_body_pairs = 0;
  std::size_t scene_geometry_pairs = 0;
  std::size_t scene_ground_contacts = 0;
  std::size_t scene_pair_contacts = 0;
  bool scene_reused = false;
  double setup_seconds = 0.0;
  // Inclusive solve time; profiling overhead is included.
  double solve_seconds = 0.0;
  std::vector<posegen_evaluation_profile_t> evaluations;
};

struct posegen_result_t {
  pose_t optimal_pose;
  Matrix3X candidate_contact_forces;
  Scalar c_comp = 0.0;
  Scalar c_gap = 0.0;
  // Residual force (head<3>) and torque (tail<3>), including gravity.
  // Like contact_force, divided by the mean mass of candidate/scene bodies
  // (targets excluded). Restore physical units before application scoring.
  // No aggregate equilibrium cost is part of the public result.
  std::map<EntityId, Vector6> net_wrench;
  std::map<EntityId, std::vector<Vector3>> contact_force;
  std::map<EntityId, std::vector<Vector3>> contact_point;
  std::map<EntityId, std::vector<Vector3>> contact_normal;
  posegen_solver_stats_t solver;
};

}  // namespace stacking_core
