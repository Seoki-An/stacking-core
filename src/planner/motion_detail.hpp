#pragma once

#include "collision_alm.hpp"

#include <stacking_core/planner/motion.hpp>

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

}  // namespace stacking_core::motion_detail
