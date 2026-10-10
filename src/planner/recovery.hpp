#pragma once
#include <stacking_core/planner/manipulation.hpp>

namespace stacking_core::detail {
  Vector3 scene_approach_direction(phase_scene_t const& phase,
                                   Scalar minimum_up);

  // One grasp to recover in its phases, the grasp phase first.
  struct recovery_request_t {
    std::vector<phase_scene_t> phases;
    grasp_candidate_t candidate;
  };

  // The recovered joint grasp, or nullopt with the failure.
  struct recovery_result_t {
    std::optional<joint_grasp_candidate_t> recovered;
    planner_failure_t failure;
  };

  // resolve_grasp_with_recovery for many grasps: IK on planner threads, then
  // the first-phase and the final joint grasp solves each as one batch.
  std::vector<recovery_result_t> resolve_grasps_with_recovery(
      std::vector<recovery_request_t> const& requests, motion_robot_t const& robot,
      gripper_model_t const& gripper, inverse_kinematics_config_t const& ik_config,
      grasp_generation_config_t const& generation,
      joint_grasp_batch_solver_t const& solve, int worker_count);

  std::optional<joint_grasp_candidate_t> resolve_grasp_with_recovery(
      std::vector<phase_scene_t> const& phases, motion_robot_t const& robot,
      gripper_model_t const& gripper, grasp_candidate_t const& candidate,
      inverse_kinematics_config_t const& ik_config,
      grasp_generation_config_t const& generation, planner_failure_t& failure);

  motion_waypoint_t subgoal_waypoint(motion_robot_t const& robot,
                                     pose_t const& tool_pose,
                                     Eigen::VectorXd const& q_goal, int steps,
                                     motion_planning_config_t const& config);
} // namespace stacking_core::detail
