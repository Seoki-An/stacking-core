#pragma once

#include "force_graph.hpp"

#include <stacking_core/collision.hpp>

#include <map>
#include <memory>
#include <set>
#include <tuple>
#include <vector>

namespace stacking_core::posegen_detail {

struct objective_eval_t {
  Scalar objective = 0.0;
  Vector6 grad = Vector6::Zero();
  Matrix6 hess = Matrix6::Zero();
  Scalar c_feq = 0.0;
  Scalar c_comp = 0.0;
  Scalar c_gap = 0.0;
  Scalar c_feq_robust = 0.0;
  std::map<EntityId, Vector6> net_wrench;
  std::map<EntityId, std::vector<Vector3>> contact_force;
  std::map<EntityId, std::vector<Vector3>> contact_point;
  std::map<EntityId, std::vector<Vector3>> contact_normal;
  posegen_force_solver_stats_t force_solver;
  int scene_graph_rebuilds = 0;
  int scene_graph_reuses = 0;
};

struct hausdorff_result_t {
  Scalar gap = 0.0;
  Vector3 point_candidate = Vector3::Zero();
  Vector3 point_target = Vector3::Zero();
  Vector3 normal = Vector3::UnitZ();
  Eigen::Matrix<Scalar, 1, 6> d_gap =
    Eigen::Matrix<Scalar, 1, 6>::Zero();
};

// Signed containment margin: max_i min_{|u|=1}(h_target_i(u) - h_candidate(u)).
// Candidate support is the maximum over its DSF components. A nonnegative
// globally minimized margin means containment in one target component. Direction
// solves are local approximations. The active component supplies the witnesses and derivatives;
// the first component wins ties. Shared CPU reference for CUDA parity tests.
[[nodiscard]] hausdorff_result_t compute_hausdorff(
  BodyInstance const& target, BodyInstance const& candidate,
  posegen_hausdorff_config_t const& config);

// One edge's solver state, kept with its contact points so a later graph can
// match it to the nearest contact between the same entities.
template <force_factor_e factor>
struct warm_start_t {
  typename force_graph::edge_t<factor>::point_array_t points;
  typename force_graph::edge_t<factor>::point_array_t normals;
  std::array<Vector3, force_graph::edge_t<factor>::cardinality> force;
  std::array<Vector3, force_graph::edge_t<factor>::cardinality>
    consensus_dual;
  std::array<Vector4, force_graph::edge_t<factor>::cardinality> contact_dual;
  std::array<Vector4, force_graph::edge_t<factor>::cardinality> auxiliary;
  Vector3 representative_force = Vector3::Zero();
  Scalar contact_multiplier = 0.0;
  bool used = false;
};

template <force_factor_e factor>
using warm_start_map_t = std::multimap<
  typename force_graph::edge_t<factor>::entity_array_t,
  warm_start_t<factor>>;

using graph_warm_start_t = std::tuple<
  warm_start_map_t<force_factor_e::ground_contact>,
  warm_start_map_t<force_factor_e::pair_contact>>;

class PoseObjective {
public:
  PoseObjective(
    posegen_config_t const& config,
    posegen_problem_t const& problem);

  [[nodiscard]] bool can_reuse(posegen_problem_t const& problem) const;
  void begin_solve(posegen_problem_t const& problem);
  [[nodiscard]] objective_eval_t eval(
    pose_t const& candidate_pose,
    posegen_evaluation_profile_t* profile = nullptr);
  void profile_scene(posegen_profile_t& profile) const;
  // Internal frozen-graph inspection for backend parity tests.
  [[nodiscard]] ForceGraph const& force_graph() const { return graph_; }

private:
  struct ground_contact_t {
    Scalar gap = 0.0;
    Scalar friction = 0.0;
    Vector3 point = Vector3::Zero();
    Vector3 normal = Vector3::UnitZ();
  };

  struct pair_contact_t {
    Scalar gap = 0.0;
    Scalar friction = 0.0;
    Vector3 point_first = Vector3::Zero();
    Vector3 point_second = Vector3::Zero();
    Vector3 normal = Vector3::UnitZ();
  };

  struct force_result_t {
    Scalar c_feq = 0.0;
    Scalar c_comp = 0.0;
    Scalar c_reg = 0.0;
    std::map<EntityId, Vector6> net_wrench;
    posegen_force_solver_stats_t solver;
  };

  [[nodiscard]] std::shared_ptr<SceneSnapshot const> make_scene(
    pose_t const& candidate_pose) const;
  void cache_scene_contacts();
  void compute_scene_components();
  [[nodiscard]] force_result_t solve_force(
    std::shared_ptr<SceneSnapshot const> const& scene,
    pose_t const& candidate_pose,
    posegen_evaluation_profile_t* profile);
  // Force cost and net wrenches of the graph's current solution.
  [[nodiscard]] force_result_t force_terms();
  // Adds weight times one candidate contact's force-dependent pose gradient
  // and Gauss-Newton Hessian at the graph's current solution.
  template <force_factor_e factor>
  void add_contact_force_gradient(
    force_graph::edge_t<factor> const& edge,
    typename force_graph::edge_t<factor>::entity_array_t const& entities,
    Scalar weight, Vector6& grad, Matrix6& hess) const;
  // Whether the solved graph gets disturbance load cases: k_robust > 0, the
  // force solve is on, and the candidate has contacts. Otherwise every case
  // would equal the nominal solution.
  [[nodiscard]] bool robust_active() const;
  // Solves the disturbance load cases on the solved graph and adds their
  // weighted cost and gradient; leaves the nominal solution in the graph.
  void add_robust_cases(objective_eval_t& out, posegen_evaluation_profile_t* profile);

  posegen_config_t const& config_;
  posegen_problem_t problem_;
  pose_t initial_pose_;
  narrow_phase_config_t narrow_config_;
  std::set<EntityId> target_ids_;
  std::set<EntityId> boundary_ids_;
  std::vector<EntityId> scene_ids_;
  std::map<EntityId, std::vector<ground_contact_t>> scene_ground_contacts_;
  std::map<std::pair<EntityId, EntityId>, std::vector<pair_contact_t>>
    scene_pair_contacts_;
  std::map<EntityId, EntityId> scene_component_;
  std::size_t scene_body_pairs_ = 0;
  std::size_t scene_geometry_pairs_ = 0;
  ForceGraph graph_;
  // Each robust load case's per-contact offset from the nominal solution at
  // the previous evaluation.
  std::array<graph_warm_start_t, 4> robust_offset_;
  bool scene_graph_ready_ = false;
  std::set<EntityId> graph_reachable_;
  int scene_graph_rebuilds_ = 0;
  int scene_graph_reuses_ = 0;
};

}  // namespace stacking_core::posegen_detail
