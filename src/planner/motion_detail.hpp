#pragma once

#include "collision_alm.hpp"

#include <stacking_core/geometry/bounding_volume.hpp>
#include <stacking_core/planner/motion.hpp>

#include <Eigen/Cholesky>

#include <map>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace stacking_core::motion_detail {

  // Samples of a grasped segment within this many of either end skip the
  // carried target's collisions, except the last sample.
  inline constexpr int grasped_collision_boundary = 3;

  enum class planning_mode_e {
    free,
    grasped,
  };

  struct joint_bounds_t {
    Eigen::VectorXd lower;
    Eigen::VectorXd upper;
    std::vector<bool> full_revolution;
    bool valid = true;
  };

  // Limits per degree of freedom, mimic joints included; a joint whose range
  // spans a full turn wraps its differences.
  [[nodiscard]] joint_bounds_t make_joint_bounds(KinematicModel const& model);

  using scene_bounds_t = std::unordered_map<EntityId, std::vector<BoundingVolume>>;

  // Everything an evaluation needs besides the path, for one motion call.
  struct solver_context_t {
    SceneView const& scene;
    motion_robot_t const& robot;
    motion_planning_config_t const& config;
    planning_mode_e mode;
    std::optional<attachment_t> attachment;
    joint_bounds_t bounds;
    // Every scene geometry's frame-space bounds.
    scene_bounds_t scene_bounds;
    motion_profile_t* profile = nullptr;
  };

  // A segment ready to optimize: its initial path, ends and grasped terminal
  // tool pose.
  struct segment_setup_t {
    std::vector<Eigen::VectorXd> path;
    Eigen::VectorXd q_init;
    Eigen::VectorXd q_goal;
    pose_t tool_goal;
  };

  struct segment_result_t {
    std::vector<Eigen::VectorXd> path;
    std::vector<std::optional<pose_t>> target_path;
    planner_solver_stats_t solver;
    bool feasible = false;
    planner_failure_t failure;
  };

  struct path_evaluation_t {
    Scalar cost = 0.0;
    Eigen::VectorXd grad;
    Scalar max_collision_violation = 0.0;
    EntityId collision_first;
    EntityId collision_second;
    int collision_sample = -1;
    Scalar collision_gap = 0.0;
    Scalar collision_margin = 0.0;
    std::map<planner_detail::collision_key_t, Scalar> collision_violations;
  };

  // One motion call as a resumable state. next_segment() resolves the next
  // waypoint's goal and initializes its segment; after the segment's path is
  // optimized, finish_segment() checks it with a final FP64 evaluation and
  // advances. done is set on completion or failure; result then holds the
  // call's result, as solve_free_motion or solve_grasped_motion returns it.
  struct motion_call_state_t {
    solver_context_t context;
    std::span<motion_waypoint_t const> waypoints;
    motion_result_t result;
    std::size_t waypoint = 0;
    Eigen::VectorXd q_initial;
    bool done = false;
  };

  [[nodiscard]] motion_call_state_t start_motion_call(
    SceneView const& scene, motion_robot_t const& robot,
    std::span<motion_waypoint_t const> waypoints,
    motion_planning_config_t const& config, std::optional<attachment_t> attachment,
    motion_profile_t* profile = nullptr);

  [[nodiscard]] std::optional<segment_setup_t> next_segment(motion_call_state_t& call);

  void finish_segment(
    motion_call_state_t& call, segment_setup_t const& setup,
    std::vector<Eigen::VectorXd> path, int iters, bool converged, Scalar path_change);

  // Optimizes the segment on the CPU, as solve_free_motion does, and
  // advances the call.
  void solve_segment_in_call(motion_call_state_t& call, segment_setup_t setup);

  // One evaluation of a segment's path, exactly as the motion solver
  // evaluates it: q_init and q_goal are the segment's ends, tool_goal the
  // grasped terminal tool pose, and alm the multipliers of the ALM round, if
  // any.
  [[nodiscard]] path_evaluation_t evaluate_motion_path(
    SceneView const& scene, motion_robot_t const& robot,
    std::optional<attachment_t> const& attachment,
    motion_planning_config_t const& config,
    std::vector<Eigen::VectorXd> const& path, Eigen::VectorXd const& q_init,
    Eigen::VectorXd const& q_goal, pose_t const& tool_goal,
    planner_detail::collision_alm_state_t const* alm = nullptr);

  // One segment's solve as a resumable state: PHR ALM rounds around FISTA
  // with a backtracking line search in the smoothness metric. A driver
  // repeatedly evaluates segment_lane_path() (with the round's multipliers
  // when segment_lane_alm() is not null) and passes the evaluation to
  // advance_segment_lane() until the phase is done.
  struct segment_lane_t {
    enum class phase_e {
      round,  // the accepted path at the start of an ALM round
      point,  // the momentum point y
      trial,  // a line-search trial from y
      final,  // the unwrapped path, without multipliers
      done,
    };
    int steps = 0;
    planning_mode_e mode = planning_mode_e::free;
    std::vector<Scalar> smooth;
    Eigen::VectorXd boundary_diag;
    Eigen::LDLT<Eigen::MatrixXd> A_solver;
    Eigen::LDLT<Eigen::MatrixXd> A_swing_solver;
    phase_e phase = phase_e::round;
    std::vector<Eigen::VectorXd> path;
    std::vector<Eigen::VectorXd> y;
    std::vector<Eigen::VectorXd> path_new;
    path_evaluation_t path_eval;
    path_evaluation_t eval_y;
    Eigen::MatrixXd natural_grad;
    // The pending trial's first-order change and metric norm.
    Scalar grad_dot_dx = 0.0;
    Scalar metric_norm_sq = 0.0;
    Scalar alpha = 0.0;
    Scalar momentum_prev = 1.0;
    Scalar path_change = 0.0;
    Scalar prev_violation = 0.0;
    int iters = 0;
    int iter = 0;
    int bt = 0;
    int outer = 0;
    bool converged = false;
    bool alm_enabled = false;
    planner_detail::collision_alm_state_t alm_state;
  };

  [[nodiscard]] segment_lane_t start_segment_lane(
    std::vector<Eigen::VectorXd> path, motion_planning_config_t const& config,
    planning_mode_e mode);

  [[nodiscard]] std::vector<Eigen::VectorXd> const& segment_lane_path(
    segment_lane_t const& lane);

  [[nodiscard]] planner_detail::collision_alm_state_t const* segment_lane_alm(
    segment_lane_t const& lane);

  void advance_segment_lane(
    segment_lane_t& lane, path_evaluation_t eval,
    motion_planning_config_t const& config, joint_bounds_t const& bounds);

}  // namespace stacking_core::motion_detail
