#pragma once

#include "collision_alm.hpp"

#include <stacking_core/planner/motion.hpp>

#include <Eigen/Cholesky>

#include <map>
#include <optional>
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
