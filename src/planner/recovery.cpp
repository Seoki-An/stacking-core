#include "recovery.hpp"
#include "parallel.hpp"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <stacking_core/collision.hpp>
#include <stacking_core/geometry/plane.hpp>
#include <stdexcept>

namespace stacking_core::detail {
  Vector3 scene_approach_direction(phase_scene_t const& phase,
                                   Scalar minimum_up) {
    if (!std::isfinite(minimum_up) || minimum_up < 0.0 || minimum_up > 1.0)
      throw std::invalid_argument(
          "minimum approach up component must be in [0,1]");
    Vector3 plane_sum = Vector3::Zero();
    BodyInstance const& target = phase.scene.body(phase.target);
    std::vector<collision_body_pair_t> bodies;
    for (EntityId id : phase.scene.entityIds()) {
      if (id == phase.target)
        continue;
      auto const& body = phase.scene.body(id);
      bool plane = false;
      for (std::size_t i = 0; i < body.model().geometryCount(); ++i) {
        auto const& geometry = body.model().geometry(i);
        if (geometry.type() == geometry_type_e::plane) {
          plane = true;
          plane_sum += static_cast<PlaneGeometry const&>(geometry).normal(
              body.frameFromBody());
        }
      }
      Scalar distance =
          (body.frameFromBody().position - target.frameFromBody().position)
              .norm();
      if (plane || (distance >= 1e-6 && distance <= 1.5))
        bodies.push_back({phase.target, id});
    }
    Vector3 up = plane_sum.norm() > 1e-9 ? Vector3(plane_sum.normalized())
                                         : Vector3::UnitZ();
    Vector3 direction = plane_sum.norm() > 1e-9 ? plane_sum : up;
    for (auto const& pair : brute_force_middle_phase(phase.scene, bodies)) {
      auto const feature =
          compute_diffable_contact(phase.scene.snapshot(), pair);
      if (std::isfinite(feature.gap) && feature.gap < 0.10) {
        // Middle phase may order the bodies: use the target's derivative block.
        if (pair.first.entity == phase.target)
          direction += feature.d_gap.leftCols<3>().transpose();
        else
          direction += feature.d_gap.middleCols<3>(6).transpose();
      }
    }
    if (direction.norm() < 1e-9)
      return up;
    direction.normalize();
    Scalar vertical = direction.dot(up);
    if (vertical < minimum_up) {
      Vector3 horizontal = direction - vertical * up;
      if (horizontal.norm() < 1e-9)
        return up;
      direction = minimum_up * up + std::sqrt(1.0 - minimum_up * minimum_up) *
                                        horizontal.normalized();
    }
    return direction;
  }

  std::vector<recovery_result_t> resolve_grasps_with_recovery(
      std::vector<recovery_request_t> const& requests, motion_robot_t const& robot,
      gripper_model_t const& gripper, inverse_kinematics_config_t const& ik_config,
      grasp_generation_config_t const& generation,
      joint_grasp_batch_solver_t const& solve, int worker_count) {
    struct item_t {
      std::vector<KinematicState> states;
      bool reachable = true;
      bool first_phase_reachable = false;
      grasp_t seed;
      bool done = false;
    };
    std::vector<item_t> items(requests.size());
    std::vector<recovery_result_t> out(requests.size());
    // IK of the fixed grasp in every phase.
    planner_parallel_for(requests.size(), worker_count, [&](std::size_t i) {
      std::vector<phase_scene_t> const& phases = requests[i].phases;
      grasp_candidate_t const& candidate = requests[i].candidate;
      item_t& item = items[i];
      auto const body_grasp = compose(
          inverse(
              phases.front().scene.body(phases.front().target).frameFromBody()),
          candidate.grasp.frame_from_grasp);
      for (auto const& phase : phases) {
        auto state = robot.initial_state;
        auto local_config = ik_config;
        auto pose = compose(
            compose(phase.scene.body(phase.target).frameFromBody(), body_grasp),
            inverse(robot.link_from_tool));
        if (robot.ik_initializer) {
          auto seed = robot.ik_initializer(state, robot.tool_link, pose);
          if (seed && seed->size() == state.positions().size() &&
              seed->allFinite()) {
            state.setPositions(*seed);
            local_config.initialization =
                inverse_kinematics_initialization_e::provided;
          }
        }
        auto ik = solve_inverse_kinematics({state, robot.tool_link, pose, false},
                                           local_config);
        if (item.states.empty())
          item.first_phase_reachable = ik.status == solve_status_e::success;
        item.reachable = item.reachable && ik.status == solve_status_e::success;
        if (ik.positions.size() == state.positions().size() &&
            ik.positions.allFinite())
          state.setPositions(ik.positions);
        item.states.push_back(std::move(state));
      }
      item.seed = candidate.grasp;
      if (item.reachable) {
        joint_grasp_candidate_t result{.grasp = candidate};
        for (auto const& state : item.states)
          result.positions.push_back(state.positions());
        out[i].recovered = std::move(result);
        item.done = true;
      }
    });

    // Legacy first recovers the fixed pick/place grasp, then constrains the
    // same body-relative grasp at both endpoints. The first solve supplies a
    // seed only; the final solve still checks every scene and joint limit.
    std::vector<std::size_t> first;
    std::vector<joint_grasp_problem_t> problems;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      if (!items[i].done && !items[i].first_phase_reachable &&
          requests[i].phases.size() > 1) {
        first.push_back(i);
        problems.push_back({{{requests[i].phases.front()}, gripper, items[i].seed},
                            {items[i].states.front()},
                            robot.tool_link,
                            robot.link_from_tool});
      }
    }
    if (!problems.empty()) {
      std::vector<joint_grasp_result_t> const results = solve(problems, generation);
      for (std::size_t j = 0; j < first.size(); ++j) {
        item_t& item = items[first[j]];
        joint_grasp_result_t const& result = results[j];
        if (result.status == solve_status_e::invalid_problem) {
          out[first[j]].failure = result.failure;
          item.done = true;
          continue;
        }
        if (result.status == solve_status_e::success && result.selected_candidate()) {
          auto const& recovered = *result.selected_candidate();
          item.states.front().setPositions(recovered.positions.front());
          item.seed = recovered.grasp.grasp;
          item.first_phase_reachable = true;
        }
      }
    }

    std::vector<std::size_t> last;
    problems.clear();
    for (std::size_t i = 0; i < requests.size(); ++i) {
      if (!items[i].done) {
        last.push_back(i);
        problems.push_back({{requests[i].phases, gripper, items[i].seed},
                            items[i].states,
                            robot.tool_link,
                            robot.link_from_tool});
      }
    }
    if (!problems.empty()) {
      std::vector<joint_grasp_result_t> const results = solve(problems, generation);
      for (std::size_t j = 0; j < last.size(); ++j) {
        joint_grasp_result_t const& result = results[j];
        recovery_result_t& value = out[last[j]];
        if (result.status != solve_status_e::success || !result.selected_candidate()) {
          value.failure = result.failure;
          if (value.failure.retryable) {
            value.failure.code = items[last[j]].first_phase_reachable
                                     ? "grasp_ik_other_phase"
                                     : "grasp_ik_first_phase";
          }
          continue;
        }
        value.recovered = *result.selected_candidate();
      }
    }
    return out;
  }

  std::optional<joint_grasp_candidate_t> resolve_grasp_with_recovery(
      std::vector<phase_scene_t> const& phases, motion_robot_t const& robot,
      gripper_model_t const& gripper, grasp_candidate_t const& candidate,
      inverse_kinematics_config_t const& ik_config,
      grasp_generation_config_t const& generation, planner_failure_t& failure) {
    std::vector<recovery_result_t> results = resolve_grasps_with_recovery(
        {{phases, candidate}}, robot, gripper, ik_config, generation,
        [](std::vector<joint_grasp_problem_t> const& problems,
           grasp_generation_config_t const& config) {
          return solve_joint_grasp_batch(problems, config, 1);
        },
        1);
    failure = std::move(results.front().failure);
    return std::move(results.front().recovered);
  }

  motion_waypoint_t subgoal_waypoint(motion_robot_t const& robot,
                                     pose_t const& tool_pose,
                                     Eigen::VectorXd const& q_goal, int steps,
                                     motion_planning_config_t const& config) {
    auto state = robot.initial_state;
    Eigen::VectorXd seed = (q_goal + state.positions()) / 2.0;
    auto const& model = state.model();
    for (std::size_t j = 0; j < model.jointCount(); ++j) {
      auto const& joint = model.joint(j);
      auto index = model.degreeOfFreedomIndex(joint.id);
      if (index && !joint.mimic && joint.limit &&
          joint.limit->upper - joint.limit->lower >= 2.0 * std::numbers::pi)
        seed(*index) = q_goal(*index);
    }
    state.setPositions(seed);
    auto pose = compose(tool_pose, inverse(robot.link_from_tool));
    auto ik = solve_inverse_kinematics(
        {state, robot.tool_link, pose, false},
        {.max_iters = config.ik_max_iters,
         .tol = config.ik_tol,
         .initialization = inverse_kinematics_initialization_e::provided});
    if (ik.status == solve_status_e::success) {
      for (std::size_t j = 0; j < model.jointCount(); ++j) {
        auto const& joint = model.joint(j);
        auto index = model.degreeOfFreedomIndex(joint.id);
        if (!index || joint.mimic || !joint.limit ||
            joint.limit->upper - joint.limit->lower < 2.0 * std::numbers::pi)
          continue;
        Scalar proposed =
            ik.positions(*index) +
            2.0 * std::numbers::pi *
                std::round((q_goal(*index) - ik.positions(*index)) /
                           (2.0 * std::numbers::pi));
        if (proposed >= joint.limit->lower && proposed <= joint.limit->upper)
          ik.positions(*index) = proposed;
      }
      return {joint_goal_t{.positions = ik.positions, .preserve_branch = true},
              steps};
    }
    // Preserve strict IK feasibility; the normal waypoint resolver can retry.
    return {link_pose_goal_t{robot.tool_link, pose}, steps};
  }
} // namespace stacking_core::detail
