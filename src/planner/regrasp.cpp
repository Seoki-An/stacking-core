#include <stacking_core/geometry/dsf_vert.hpp>
#include <stacking_core/planner/regrasp.hpp>

#include "parallel.hpp"
#include "motion_trace.hpp"
#include "recovery.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace stacking_core {
  namespace {

    using planner_clock_t = std::chrono::steady_clock;

    Scalar elapsed_seconds(planner_clock_t::time_point start) {
      return std::chrono::duration<Scalar>(planner_clock_t::now() - start)
        .count();
    }

    struct regrasp_leg_t {
      bool feasible = false;
      solve_status_e status = solve_status_e::infeasible;
      std::vector<plan_segment_t> segments;
      std::vector<grasp_event_t> events;
      Scalar score = 0.0;
      planner_failure_t failure;
    };

    regrasp_pose_result_t invalid_pose_result(
      std::string code, std::string message) {
      return regrasp_pose_result_t {
        .status = solve_status_e::invalid_problem,
        .poses = {},
        .solver = {},
        .failure =
          {
            .code = std::move(code),
            .message = std::move(message),
            .retryable = false,
          },
      };
    }

    plan_result_t invalid_plan_result(std::string code, std::string message) {
      return plan_result_t {
        .status = solve_status_e::invalid_problem,
        .candidates = {},
        .selected_index = std::nullopt,
        .failure =
          {
            .code = std::move(code),
            .message = std::move(message),
            .retryable = false,
          },
        .timings = {},
      };
    }

    bool valid_config(regrasp_config_t const& config) {
      return std::isfinite(config.minimum_approach_up_component) &&
        config.minimum_approach_up_component >= 0.0 &&
        config.minimum_approach_up_component <= 1.0 &&
        config.approach_dir_tool.allFinite() &&
        config.approach_dir_tool.norm() > 0.0 &&
        std::isfinite(config.approach_distance) &&
        config.approach_distance >= 0.0 &&
        std::isfinite(config.target_pos_tol) && config.target_pos_tol >= 0.0 &&
        std::isfinite(config.target_rot_tol) && config.target_rot_tol >= 0.0 &&
        std::isfinite(config.max_handoff_orientation_distance) &&
        config.max_handoff_orientation_distance >= 0.0 &&
        config.max_handoff_orientation_distance <= std::numbers::pi &&
        config.move_steps >= 2 && config.grasp_steps >= 2 &&
        config.yaw_samples >= 1 && config.max_candidates >= 1 &&
        config.worker_count >= 0;
    }

    Matrix3 basis_from_z(Vector3 z) {
      z.normalize();
      Vector3 x;
      if (z.x() != 0.0 || z.y() != 0.0) {
        x = Vector3 {-z.y(), z.x(), 0.0};
      } else {
        x = Vector3 {0.0, -z.z(), z.y()};
      }
      x.normalize();
      Matrix3 R;
      R.col(0) = x;
      R.col(1) = z.cross(x);
      R.col(2) = z;
      return R;
    }

    Scalar support_height_about(
      BodyModel const& body, Vector3 const& dir, Vector3 const& ref_body) {
      Scalar height = -std::numeric_limits<Scalar>::infinity();
      for (std::size_t i = 0; i < body.geometryCount(); ++i) {
        Geometry const& geometry = body.geometry(i);
        if (geometry.type() != geometry_type_e::dsf_vert) {
          continue;
        }
        auto const& dsf = static_cast<DsfVertGeometry const&>(geometry);
        support_t const support =
          dsf.support(dir, pose_t {-ref_body, Quaternion::Identity()});
        height = std::max(height, support.h);
      }
      return height;
    }

    pose_t resting_pose(
      BodyModel const& body, stable_pose_t const& stable,
      Vector3 const& ref_body, Vector3 const& handoff_position, Scalar yaw) {
      Matrix3 const R_0 = basis_from_z(-stable.resting_dir_body).transpose();
      Matrix3 const R =
        Eigen::AngleAxis<Scalar> {yaw, Vector3::UnitZ()}.toRotationMatrix() *
        R_0;
      Scalar const height =
        support_height_about(body, stable.resting_dir_body, ref_body);
      Vector3 ref_frame = handoff_position;
      ref_frame.z() += height;
      return pose_t {ref_frame - R * ref_body, Quaternion {R}};
    }

    bool pose_close(
      pose_t const& first, pose_t const& second,
      regrasp_config_t const& config) {
      return (first.position - second.position).norm() <=
        config.target_pos_tol &&
        first.orientation.angularDistance(second.orientation) <=
        config.target_rot_tol;
    }

    phase_scene_t phase_with_target_pose(
      phase_scene_t const& phase, pose_t const& frame_from_target) {
      std::vector<EntityId> ids(
        phase.scene.entityIds().begin(), phase.scene.entityIds().end());
      std::vector<BodyInstance> bodies;
      bodies.reserve(ids.size());
      for (EntityId id : ids) {
        BodyInstance const& source = phase.scene.body(id);
        bodies.emplace_back(body_instance_config_t {
          .id = id,
          .model = source.modelPtr(),
          .frame_from_body =
            id == phase.target ? frame_from_target : source.frameFromBody(),
          .motion = source.motion(),
          .mobility = source.mobility(),
        });
      }
      auto snapshot = std::make_shared<SceneSnapshot>(scene_snapshot_config_t {
        .frame = phase.scene.frame(),
        .bodies = std::move(bodies),
      });
      return phase_scene_t {
        .scene = SceneView {std::move(snapshot), std::move(ids)},
        .target = phase.target,
      };
    }

    motion_robot_t robot_at(
      motion_robot_t const& robot, Eigen::VectorXd const& positions,
      Scalar opening) {
      motion_robot_t result = robot;
      result.initial_state.setPositions(positions);
      result.gripper_opening = opening;
      return result;
    }

    pose_t link_pose_from_tool(
      motion_robot_t const& robot, pose_t const& frame_from_tool) {
      return compose(frame_from_tool, inverse(robot.link_from_tool));
    }

    motion_waypoint_t tool_waypoint(
      motion_robot_t const& robot, pose_t const& frame_from_tool, int steps) {
      return motion_waypoint_t {
        .goal =
          link_pose_goal_t {
            .link = robot.tool_link,
            .frame_from_link = link_pose_from_tool(robot, frame_from_tool),
          },
        .steps = steps,
      };
    }

    motion_waypoint_t joint_waypoint(
      Eigen::VectorXd const& positions, int steps) {
      return motion_waypoint_t {
        .goal =
          joint_goal_t {
            .positions = positions,
            .preserve_branch = false,
          },
        .steps = steps,
      };
    }

    pose_t tool_pose_at(
      motion_robot_t const& robot, Eigen::VectorXd const& positions) {
      KinematicState state = robot.initial_state;
      state.setPositions(positions);
      KinematicSnapshot const snapshot = forward_kinematics(state);
      return compose(
        snapshot.frameFromLink(robot.tool_link), robot.link_from_tool);
    }

    attachment_t attachment_at(
      phase_scene_t const& phase, motion_robot_t const& robot,
      Eigen::VectorXd const& positions) {
      KinematicState state = robot.initial_state;
      state.setPositions(positions);
      KinematicSnapshot const snapshot = forward_kinematics(state);
      return attachment_t {
        .body = phase.target,
        .link = robot.tool_link,
        .link_from_body = compose(
          inverse(snapshot.frameFromLink(robot.tool_link)),
          phase.scene.body(phase.target).frameFromBody()),
      };
    }

    Eigen::VectorXd endpoint(motion_result_t const& motion) {
      return motion.trajectory.samples.back().robot.positions;
    }

    void set_static_target(trajectory_t& trajectory, pose_t const& pose) {
      for (trajectory_sample_t& sample : trajectory.samples) {
        sample.frame_from_target = pose;
      }
    }

    planner_failure_t stage_failure(
      planning_stage_e stage, motion_result_t const& motion) {
      auto stage_code = [](planning_stage_e value) {
        switch (value) {
        case planning_stage_e::pick_approach:
          return "regrasp_pick_approach_motion";
        case planning_stage_e::pick_retreat:
          return "regrasp_pick_retreat_motion";
        case planning_stage_e::transfer:
          return "regrasp_transfer_motion";
        case planning_stage_e::handoff_place:
          return "regrasp_to_handoff_motion";
        case planning_stage_e::handoff_retreat:
          return "regrasp_handoff_retreat_motion";
        case planning_stage_e::handoff_approach:
          return "regrasp_handoff_approach_motion";
        case planning_stage_e::handoff_pick:
          return "regrasp_from_handoff_motion";
        case planning_stage_e::place_approach:
          return "regrasp_place_approach_motion";
        case planning_stage_e::place_retreat:
          return "regrasp_place_retreat_motion";
        }
        return "regrasp_motion";
      };
      return planner_failure_t {
        .code = stage_code(stage),
        .message = motion.failure.message.empty()
          ? "regrasp motion did not satisfy its target boundary"
          : motion.failure.message,
        .retryable = motion.failure.retryable,
      };
    }

    std::optional<pose_t> terminal_target(motion_result_t const& motion) {
      if (motion.trajectory.samples.empty()) {
        return std::nullopt;
      }
      return motion.trajectory.samples.back().frame_from_target;
    }

    // A pick or place leg: one grasp at one handoff pose. The robot acquires
    // the target in the first phase and releases it in the second: pick, then
    // handoff for a pick leg; handoff, then place for a place leg.
    struct leg_t {
      bool pick = true;
      phase_scene_t const* first = nullptr;
      phase_scene_t const* second = nullptr;
      grasp_candidate_t candidate;
      // Joint subgoals from grasp recovery for the grasp phase and the
      // handoff, or empty without recovery.
      std::vector<Eigen::VectorXd> recovered_positions;
      pose_t grasp_first;
      pose_t grasp_second;
      std::array<planning_stage_e, 4> stages;
    };

    // The phases in which a leg's grasp is recovered: its grasp phase, then
    // the handoff.
    detail::recovery_request_t recovery_request(
      regrasp_problem_t const& problem, phase_scene_t const& handoff,
      grasp_candidate_t const& candidate, bool pick) {
      return {{pick ? problem.pick : problem.place, handoff}, candidate};
    }

    // The leg of a candidate, given its grasp recovery when enabled, or
    // nullopt with failure set when recovery failed.
    std::optional<leg_t> make_leg(
      regrasp_problem_t const& problem, phase_scene_t const& handoff,
      grasp_candidate_t const& initial_candidate, bool pick,
      regrasp_config_t const& config, detail::recovery_result_t const* recovery,
      planner_failure_t& failure) {
      phase_scene_t const& grasp_phase = pick ? problem.pick : problem.place;
      leg_t leg {
        .pick = pick,
        .first = pick ? &problem.pick : &handoff,
        .second = pick ? &handoff : &problem.place,
        .candidate = initial_candidate,
        .recovered_positions = {},
        .grasp_first = {},
        .grasp_second = {},
        .stages = pick
          ? std::array {planning_stage_e::pick_approach, planning_stage_e::pick_retreat,
                        planning_stage_e::handoff_place, planning_stage_e::handoff_retreat}
          : std::array {planning_stage_e::handoff_approach, planning_stage_e::handoff_pick,
                        planning_stage_e::place_approach, planning_stage_e::place_retreat},
      };
      if (config.joint_grasp_recovery) {
        if (!problem.gripper.has_value()) {
          failure = {.code = "missing_recovery_gripper",
                     .message = "joint grasp recovery requires a gripper", .retryable = false};
          return std::nullopt;
        }
        if (!recovery->recovered.has_value()) {
          failure = recovery->failure;
          if (failure.retryable) failure.code =
            failure.code == "grasp_ik_first_phase"
              ? (pick ? "regrasp_pick_ik_recovery" : "regrasp_place_ik_recovery")
              : (pick ? "regrasp_ac_ik_recovery" : "regrasp_bc_ik_recovery");
          return std::nullopt;
        }
        leg.candidate = recovery->recovered->grasp;
        leg.recovered_positions = recovery->recovered->positions;
      }
      BodyInstance const& grasp_target = grasp_phase.scene.body(grasp_phase.target);
      BodyInstance const& handoff_target = handoff.scene.body(handoff.target);
      pose_t const body_from_grasp = compose(
        inverse(grasp_target.frameFromBody()), leg.candidate.grasp.frame_from_grasp);
      pose_t const grasp_handoff = compose(handoff_target.frameFromBody(), body_from_grasp);
      leg.grasp_first = pick ? leg.candidate.grasp.frame_from_grasp : grasp_handoff;
      leg.grasp_second = pick ? grasp_handoff : leg.candidate.grasp.frame_from_grasp;
      return leg;
    }

    constexpr std::array<Scalar, 4> approach_scales {1.0, 0.75, 0.5, 0.25};

    // One approach scale of a leg: up to four motion calls, each starting
    // where the previous one ended.
    struct leg_attempt_t {
      leg_t const* leg = nullptr;
      int scale = 0;
      // The next motion call, or 4 once the attempt succeeded.
      int stage = 0;
      pose_t approach_first;
      pose_t approach_second;
      std::array<trajectory_t, 4> trajectories;
      Eigen::VectorXd q_acquire;
      Eigen::VectorXd q_release;
      attachment_t attachment;
      bool done = false;
      regrasp_leg_t out;
    };

    leg_attempt_t start_attempt(
      leg_t const& leg, int scale_index, regrasp_config_t const& config) {
      Scalar const scale = approach_scales[static_cast<std::size_t>(scale_index)];
      Vector3 const approach_axis = config.approach_dir_tool.normalized();
      leg_attempt_t attempt {.leg = &leg, .scale = scale_index};
      attempt.approach_first = leg.grasp_first;
      attempt.approach_first.position += scale * config.approach_distance *
        (config.scene_approach
          ? detail::scene_approach_direction(*leg.first, config.minimum_approach_up_component)
          : transform_vector(leg.grasp_first, approach_axis));
      attempt.approach_second = leg.grasp_second;
      attempt.approach_second.position += scale * config.approach_distance *
        (config.scene_approach
          ? detail::scene_approach_direction(*leg.second, config.minimum_approach_up_component)
          : transform_vector(leg.grasp_second, approach_axis));
      attempt.out.score = leg.candidate.score;
      return attempt;
    }

    // The attempt's next motion call.
    motion_request_t attempt_request(
      leg_attempt_t const& attempt, regrasp_problem_t const& problem,
      regrasp_config_t const& config) {
      leg_t const& leg = *attempt.leg;
      motion_robot_t const& robot = problem.robot;
      bool const recovery = config.joint_grasp_recovery;
      // The grasp phase's subgoal is first in the recovered positions.
      Eigen::VectorXd const* subgoal_first = recovery
        ? &leg.recovered_positions[leg.pick ? 0 : 1] : nullptr;
      Eigen::VectorXd const* subgoal_second = recovery
        ? &leg.recovered_positions[leg.pick ? 1 : 0] : nullptr;
      auto approach = [&](pose_t const& tool_pose, Eigen::VectorXd const* subgoal, int steps) {
        return subgoal != nullptr
          ? detail::subgoal_waypoint(robot, tool_pose, *subgoal, steps, config.motion)
          : tool_waypoint(robot, tool_pose, steps);
      };
      Eigen::VectorXd const q_home = robot.initial_state.positions();
      Scalar const opening = leg.candidate.grasp.opening;
      switch (attempt.stage) {
      case 0:
        return {free_motion_problem_t {
                  .scene = leg.first->scene,
                  .robot = robot_at(robot, q_home, robot.gripper_opening),
                  .waypoints =
                    {
                      approach(attempt.approach_first, subgoal_first, config.move_steps),
                      tool_waypoint(robot, leg.grasp_first, config.grasp_steps),
                    },
                },
                config.motion};
      case 1:
        return {grasped_motion_problem_t {
                  .scene = leg.first->scene,
                  .robot = robot_at(robot, attempt.q_acquire, opening),
                  .attachment = attempt.attachment,
                  .waypoints = {approach(attempt.approach_first, subgoal_first, config.grasp_steps)},
                },
                config.motion};
      case 2: {
        attachment_t attachment = attempt.attachment;
        attachment.body = leg.second->target;
        return {grasped_motion_problem_t {
                  .scene = leg.second->scene,
                  .robot = robot_at(
                    robot, attempt.trajectories[1].samples.back().robot.positions, opening),
                  .attachment = attachment,
                  .waypoints =
                    {
                      approach(attempt.approach_second, subgoal_second, config.move_steps),
                      tool_waypoint(robot, leg.grasp_second, config.grasp_steps),
                    },
                },
                config.motion};
      }
      default:
        return {free_motion_problem_t {
                  .scene = leg.second->scene,
                  .robot = robot_at(robot, attempt.q_release, robot.gripper_opening),
                  .waypoints =
                    {
                      approach(attempt.approach_second, subgoal_second, config.grasp_steps),
                      joint_waypoint(q_home, config.move_steps),
                    },
                },
                config.motion};
      }
    }

    // Advances the attempt by the result of its next motion call.
    void advance_attempt(
      leg_attempt_t& attempt, motion_result_t motion,
      regrasp_problem_t const& problem, regrasp_config_t const& config) {
      leg_t const& leg = *attempt.leg;
      planning_stage_e const stage = leg.stages[static_cast<std::size_t>(attempt.stage)];
      pose_t const& first_target = leg.first->scene.body(leg.first->target).frameFromBody();
      pose_t const& second_target = leg.second->scene.body(leg.second->target).frameFromBody();
      auto fail = [&](solve_status_e status) {
        attempt.out.status = status;
        attempt.out.failure = stage_failure(stage, motion);
        attempt.done = true;
      };
      if (attempt.stage == 2) {
        std::optional<pose_t> const released_target = terminal_target(motion);
        if (
          motion.status != solve_status_e::success || !released_target.has_value() ||
          !pose_close(*released_target, second_target, config)) {
          fail(motion.status == solve_status_e::success ? solve_status_e::infeasible
                                                        : motion.status);
          if (config.joint_grasp_recovery && motion.status == solve_status_e::success) {
            attempt.out.failure.code = leg.pick ? "regrasp_handoff_target_boundary"
                                                : "regrasp_place_target_boundary";
            attempt.out.failure.retryable = leg.pick;
            attempt.out.failure.message = released_target
              ? "target boundary mismatch: position_error=" + std::to_string((released_target->position - second_target.position).norm())
                + " m (limit=" + std::to_string(config.target_pos_tol) + "), rotation_error="
                + std::to_string(released_target->orientation.angularDistance(second_target.orientation))
                + " rad (limit=" + std::to_string(config.target_rot_tol) + ")"
              : "motion returned no terminal target pose";
          }
          return;
        }
      } else if (motion.status != solve_status_e::success) {
        fail(motion.status);
        return;
      }
      switch (attempt.stage) {
      case 0:
        set_static_target(motion.trajectory, first_target);
        attempt.q_acquire = endpoint(motion);
        attempt.attachment = attachment_at(*leg.first, problem.robot, attempt.q_acquire);
        break;
      case 2:
        attempt.q_release = endpoint(motion);
        break;
      case 3:
        set_static_target(motion.trajectory, second_target);
        break;
      default:
        break;
      }
      attempt.trajectories[static_cast<std::size_t>(attempt.stage)] = std::move(motion.trajectory);
      if (++attempt.stage < 4) {
        return;
      }
      std::array<motion_mode_e, 4> const modes {
        motion_mode_e::free, motion_mode_e::attached, motion_mode_e::attached,
        motion_mode_e::free};
      for (std::size_t i = 0; i < 4; ++i) {
        attempt.out.segments.push_back(plan_segment_t {
          .stage = leg.stages[i],
          .mode = modes[i],
          .trajectory = std::move(attempt.trajectories[i]),
        });
      }
      attempt.out.events = {
        grasp_event_t {
          .event = grasp_event_e::acquire,
          .segment_index = 0,
          .sample_index = attempt.out.segments[0].trajectory.samples.size() - 1,
          .grasp =
            grasp_t {
              .frame_from_grasp = tool_pose_at(problem.robot, attempt.q_acquire),
              .opening = leg.candidate.grasp.opening,
            },
        },
        grasp_event_t {
          .event = grasp_event_e::release,
          .segment_index = 2,
          .sample_index = attempt.out.segments[2].trajectory.samples.size() - 1,
          .grasp =
            grasp_t {
              .frame_from_grasp = tool_pose_at(problem.robot, attempt.q_release),
              .opening = leg.candidate.grasp.opening,
            },
        },
      };
      attempt.out.feasible = true;
      attempt.out.status = solve_status_e::success;
      attempt.done = true;
    }

    motion_result_t solve_request_at(
      detail::motion_site_t const& site, planning_stage_e stage,
      motion_request_t const& request) {
      return std::visit(
        [&](auto const& problem) {
          return detail::solve_motion_at(site, stage, problem, request.config);
        },
        request.problem);
    }

    // A leg on the calling thread: approach scales in turn until one
    // succeeds.
    regrasp_leg_t solve_leg(
      regrasp_problem_t const& problem, phase_scene_t const& handoff,
      grasp_candidate_t const& candidate, bool pick, regrasp_config_t const& config,
      detail::motion_site_t site) {
      regrasp_leg_t last;
      std::optional<detail::recovery_result_t> recovery;
      if (config.joint_grasp_recovery && problem.gripper.has_value()) {
        detail::recovery_request_t const request =
          recovery_request(problem, handoff, candidate, pick);
        recovery.emplace();
        recovery->recovered = detail::resolve_grasp_with_recovery(
          request.phases, problem.robot, *problem.gripper, candidate,
          config.inverse_kinematics, config.grasp_generation, recovery->failure);
      }
      std::optional<leg_t> const leg = make_leg(
        problem, handoff, candidate, pick, config,
        recovery.has_value() ? &*recovery : nullptr, last.failure);
      if (!leg.has_value()) {
        return last;
      }
      for (int scale = 0; scale < static_cast<int>(approach_scales.size()); ++scale) {
        site.scale = scale;
        leg_attempt_t attempt = start_attempt(*leg, scale, config);
        while (!attempt.done) {
          motion_result_t motion = solve_request_at(
            site, leg->stages[static_cast<std::size_t>(attempt.stage)],
            attempt_request(attempt, problem, config));
          advance_attempt(attempt, std::move(motion), problem, config);
        }
        if (attempt.out.feasible) {
          return std::move(attempt.out);
        }
        last = std::move(attempt.out);
      }
      return last;
    }

    // Adds one handoff pose's legs to result, as the CPU algorithm does
    // after each pose. True when the result is final: a leg found the
    // problem invalid, or max_candidates pairs were found.
    bool add_handoff_legs(
      plan_result_t& result, std::vector<regrasp_leg_t> const& pick_legs,
      std::vector<regrasp_leg_t> const& place_legs, regrasp_config_t const& config) {
      result.timings.motion_candidates += pick_legs.size() + place_legs.size();
      for (auto const* legs : {&pick_legs, &place_legs}) {
        for (regrasp_leg_t const& leg : *legs) {
          if (leg.status == solve_status_e::invalid_problem) {
            result.status = solve_status_e::invalid_problem;
            result.candidates.clear();
            result.selected_index = std::nullopt;
            result.failure = leg.failure;
            return true;
          }
          if (
            !leg.feasible && result.failure.code == "regrasp_motion_infeasible" &&
            !leg.failure.code.empty()) {
            result.failure = leg.failure;
          }
        }
      }

      std::vector<std::pair<std::size_t, std::size_t>> pairs;
      for (std::size_t i = 0; i < pick_legs.size(); ++i) {
        for (std::size_t j = 0; j < place_legs.size(); ++j) {
          if (pick_legs[i].feasible && place_legs[j].feasible) {
            pairs.emplace_back(i, j);
          }
        }
      }
      std::sort(pairs.begin(), pairs.end(), [&](auto const& a, auto const& b) {
        return pick_legs[a.first].score + place_legs[a.second].score >
          pick_legs[b.first].score + place_legs[b.second].score;
      });
      for (auto const& [pick_index, place_index] : pairs) {
        regrasp_leg_t const& pick_leg = pick_legs[pick_index];
        regrasp_leg_t const& place_leg = place_legs[place_index];
        plan_candidate_t candidate;
        candidate.score = pick_leg.score + place_leg.score;
        candidate.segments = pick_leg.segments;
        candidate.segments.insert(
          candidate.segments.end(), place_leg.segments.begin(),
          place_leg.segments.end());
        candidate.grasp_events = pick_leg.events;
        for (grasp_event_t event : place_leg.events) {
          event.segment_index += pick_leg.segments.size();
          candidate.grasp_events.push_back(std::move(event));
        }
        result.candidates.push_back(std::move(candidate));
        if (
          result.candidates.size() >=
          static_cast<std::size_t>(config.max_candidates)) {
          result.status = solve_status_e::success;
          result.selected_index = 0;
          result.failure = {};
          return true;
        }
      }
      return false;
    }

    detail::motion_site_t leg_site(
      MotionTrace* trace, std::size_t candidate, int handoff) {
      return detail::motion_site_t {
        .trace = trace,
        .planner = motion_planner_e::regrasp,
        .candidate = static_cast<int>(candidate),
        .handoff = handoff,
        .scale = 0,
        .solver = nullptr,
      };
    }

    // The CPU algorithm: handoff poses in order, each pose's legs on planner
    // threads.
    void solve_handoffs_in_turn(
      plan_result_t& result, regrasp_problem_t const& problem,
      std::vector<regrasp_pose_t> const& poses, regrasp_config_t const& config,
      MotionTrace* trace) {
      std::size_t const pick_count = problem.pick_grasps.size();
      for (std::size_t h = 0; h < poses.size(); ++h) {
        phase_scene_t const handoff =
          phase_with_target_pose(problem.handoff, poses[h].frame_from_body);
        std::vector<regrasp_leg_t> pick_legs(pick_count);
        std::vector<regrasp_leg_t> place_legs(problem.place_grasps.size());
        detail::planner_parallel_for(
          pick_count + problem.place_grasps.size(), config.worker_count,
          [&](std::size_t i) {
            bool const pick = i < pick_count;
            std::size_t const index = pick ? i : i - pick_count;
            (pick ? pick_legs : place_legs)[index] = solve_leg(
              problem, handoff, (pick ? problem.pick_grasps : problem.place_grasps)[index],
              pick, config, leg_site(trace, index, static_cast<int>(h)));
          });
        if (add_handoff_legs(result, pick_legs, place_legs, config)) {
          return;
        }
      }
    }

    // The batched algorithm. Every approach scale of every admitted leg
    // starts at once, and each batch solves the next motion call of every
    // attempt still needed. A leg's outcome is its smallest succeeding
    // scale, or its last scale's failure, and handoff poses are added to the
    // result in order, so the result equals the CPU algorithm's for the same
    // motion results. Grasp recovery on planner threads is CPU work per leg
    // and handoff pose, so then a pose is admitted only once every earlier
    // pose is added; otherwise every pose is admitted at once, and the
    // recoveries of the admitted legs run as batches.
    void solve_handoffs_batched(
      plan_result_t& result, regrasp_problem_t const& problem,
      std::vector<regrasp_pose_t> const& poses, regrasp_config_t const& config,
      MotionTrace* trace) {
      std::size_t const pick_count = problem.pick_grasps.size();
      std::size_t const leg_count = pick_count + problem.place_grasps.size();
      std::size_t const scale_count = approach_scales.size();
      std::size_t const window =
        config.joint_grasp_recovery && !config.joint_grasp_batch_solver ? 1 : poses.size();
      std::vector<phase_scene_t> handoffs;
      handoffs.reserve(poses.size());
      for (regrasp_pose_t const& pose : poses) {
        handoffs.push_back(phase_with_target_pose(problem.handoff, pose.frame_from_body));
      }
      // Leg k is candidate k % leg_count, pick candidates first, at handoff
      // pose k / leg_count; its attempts are k * scale_count + s.
      std::size_t const total = poses.size() * leg_count;
      std::vector<std::optional<leg_t>> legs(total);
      std::vector<regrasp_leg_t> outcomes(total);
      std::vector<leg_attempt_t> attempts(total * scale_count);
      std::vector<bool> cancelled(attempts.size(), false);
      auto pick_of = [&](std::size_t k) { return k % leg_count < pick_count; };
      auto index_of = [&](std::size_t k) {
        return pick_of(k) ? k % leg_count : k % leg_count - pick_count;
      };
      std::size_t admitted = 0;
      std::size_t committed = 0;
      // Builds the legs of the poses within the window; a failed recovery
      // leaves the leg's attempts done.
      auto admit = [&]() {
        std::size_t const end = std::min(poses.size(), committed + window);
        if (end <= admitted) {
          return;
        }
        std::size_t const first = admitted * leg_count;
        std::size_t const count = (end - admitted) * leg_count;
        auto candidate_of = [&](std::size_t k) -> grasp_candidate_t const& {
          return (pick_of(k) ? problem.pick_grasps : problem.place_grasps)[index_of(k)];
        };
        std::vector<detail::recovery_result_t> recoveries;
        if (config.joint_grasp_recovery && problem.gripper.has_value()) {
          std::vector<detail::recovery_request_t> requests;
          for (std::size_t k = first; k < first + count; ++k) {
            requests.push_back(
              recovery_request(problem, handoffs[k / leg_count], candidate_of(k), pick_of(k)));
          }
          joint_grasp_batch_solver_t const solve = config.joint_grasp_batch_solver
            ? config.joint_grasp_batch_solver
            : joint_grasp_batch_solver_t {
                [&](std::vector<joint_grasp_problem_t> const& problems,
                    grasp_generation_config_t const& generation) {
                  return solve_joint_grasp_batch(problems, generation, config.worker_count);
                }};
          recoveries = detail::resolve_grasps_with_recovery(
            requests, problem.robot, *problem.gripper, config.inverse_kinematics,
            config.grasp_generation, solve, config.worker_count);
        }
        for (std::size_t k = first; k < first + count; ++k) {
          legs[k] = make_leg(
            problem, handoffs[k / leg_count], candidate_of(k), pick_of(k), config,
            recoveries.empty() ? nullptr : &recoveries[k - first], outcomes[k].failure);
        }
        for (std::size_t k = first; k < end * leg_count; ++k) {
          for (std::size_t s = 0; s < scale_count; ++s) {
            if (legs[k].has_value()) {
              attempts[k * scale_count + s] = start_attempt(*legs[k], static_cast<int>(s), config);
            } else {
              attempts[k * scale_count + s].done = true;
            }
          }
        }
        admitted = end;
      };
      // Whether leg k's outcome is known: its smallest succeeding scale, or
      // its last scale's failure once all failed.
      auto settled = [&](std::size_t k) {
        if (!legs[k].has_value()) {
          return true;
        }
        leg_attempt_t const* scales = &attempts[k * scale_count];
        for (std::size_t s = 0; s < scale_count; ++s) {
          if (!scales[s].done) {
            return false;
          }
          if (scales[s].out.feasible) {
            outcomes[k] = scales[s].out;
            return true;
          }
        }
        outcomes[k] = scales[scale_count - 1].out;
        return true;
      };

      while (true) {
        admit();
        // Cancel the scales above a leg's smallest success.
        for (std::size_t k = committed * leg_count; k < admitted * leg_count; ++k) {
          bool success = false;
          for (std::size_t s = 0; s < scale_count; ++s) {
            std::size_t const a = k * scale_count + s;
            cancelled[a] = cancelled[a] || success;
            success = success || (attempts[a].done && attempts[a].out.feasible);
          }
        }
        bool added = false;
        while (committed < admitted) {
          bool ready = true;
          for (std::size_t k = committed * leg_count; k < (committed + 1) * leg_count; ++k) {
            ready = ready && settled(k);
          }
          if (!ready) {
            break;
          }
          auto first = outcomes.begin() + static_cast<std::ptrdiff_t>(committed * leg_count);
          std::vector<regrasp_leg_t> const pick_legs(first, first + static_cast<std::ptrdiff_t>(pick_count));
          std::vector<regrasp_leg_t> const place_legs(
            first + static_cast<std::ptrdiff_t>(pick_count), first + static_cast<std::ptrdiff_t>(leg_count));
          if (add_handoff_legs(result, pick_legs, place_legs, config)) {
            return;
          }
          ++committed;
          added = true;
        }
        if (committed == poses.size()) {
          return;
        }
        if (added) {
          continue;
        }

        std::vector<std::size_t> live;
        std::vector<motion_request_t> requests;
        for (std::size_t a = committed * leg_count * scale_count;
             a < admitted * leg_count * scale_count; ++a) {
          if (!attempts[a].done && !cancelled[a]) {
            live.push_back(a);
            requests.push_back(attempt_request(attempts[a], problem, config));
          }
        }
        std::vector<motion_result_t> motions = config.motion_batch_solver(requests);
        for (std::size_t i = 0; i < live.size(); ++i) {
          leg_attempt_t& attempt = attempts[live[i]];
          std::size_t const k = live[i] / scale_count;
          if (trace != nullptr) {
            trace->add(motion_call_t {
              .planner = motion_planner_e::regrasp,
              .candidate = static_cast<int>(index_of(k)),
              .handoff = static_cast<int>(k / leg_count),
              .scale = attempt.scale,
              .stage = attempt.leg->stages[static_cast<std::size_t>(attempt.stage)],
              .problem = requests[i].problem,
              .config = requests[i].config,
              .result = motions[i],
              .profile = {},
            });
          }
          advance_attempt(attempt, std::move(motions[i]), problem, config);
        }
      }
    }

    bool valid_phase(phase_scene_t const& phase) {
      return phase.target.valid() &&
        phase.scene.findBody(phase.target) != nullptr;
    }

    bool valid_grasp_candidate(grasp_candidate_t const& candidate) {
      return is_valid(candidate.grasp.frame_from_grasp) &&
        std::isfinite(candidate.grasp.opening) &&
        std::isfinite(candidate.score);
    }

  }  // namespace

  regrasp_pose_result_t generate_regrasp_poses(
    regrasp_pose_problem_t const& problem, regrasp_config_t const& config) {
    if (!valid_config(config)) {
      return invalid_pose_result(
        "invalid_config", "regrasp configuration is invalid");
    }
    if (
      problem.body_model == nullptr ||
      !is_valid(problem.frame_from_body_pick) ||
      !is_valid(problem.frame_from_body_place) ||
      !problem.handoff_position.allFinite()) {
      return invalid_pose_result(
        "invalid_pose_problem",
        "regrasp pose generation requires a body and finite poses");
    }

    stable_pose_result_t const stable = solve_stable_poses(
      stable_pose_problem_t {
        .body_model = problem.body_model,
        .com_offset_body = Vector3::Zero(),
      },
      config.stable_pose);
    if (stable.status != solve_status_e::success) {
      return regrasp_pose_result_t {
        .status = stable.status,
        .poses = {},
        .solver = stable.solver,
        .failure = stable.failure,
      };
    }

    regrasp_pose_result_t result {
      .status = solve_status_e::success,
      .poses = {},
      .solver = stable.solver,
      .failure = {},
    };
    result.poses.reserve(
      stable.poses.size() * static_cast<std::size_t>(config.yaw_samples));
    for (stable_pose_t const& pose : stable.poses) {
      for (int i = 0; i < config.yaw_samples; ++i) {
        Scalar const yaw = 2.0 * std::numbers::pi * i / config.yaw_samples;
        pose_t const frame_from_body = resting_pose(
          *problem.body_model, pose, stable.reference_point_body,
          problem.handoff_position, yaw);
        if (
          frame_from_body.orientation.angularDistance(
            problem.frame_from_body_pick.orientation) >
            config.max_handoff_orientation_distance ||
          frame_from_body.orientation.angularDistance(
            problem.frame_from_body_place.orientation) >
            config.max_handoff_orientation_distance) {
          continue;
        }
        result.poses.push_back(regrasp_pose_t {
          .stable_pose = pose,
          .frame_from_body = frame_from_body,
          .yaw = yaw,
        });
      }
    }
    if (result.poses.empty()) {
      result.status = solve_status_e::infeasible;
      result.failure = planner_failure_t {
        .code = "no_handoff_pose",
        .message =
          "no stable handoff orientation passed the pick/place rotation gate",
        .retryable = false,
      };
    }
    return result;
  }

  plan_result_t solve_regrasp(
    regrasp_problem_t const& problem, regrasp_config_t const& config,
    MotionTrace* trace) {
    if (!valid_config(config)) {
      return invalid_plan_result(
        "invalid_config", "regrasp configuration is invalid");
    }
    if (
      !valid_phase(problem.pick) || !valid_phase(problem.handoff) ||
      !valid_phase(problem.place)) {
      return invalid_plan_result(
        "invalid_phase", "every regrasp phase must contain its target");
    }
    if (
      problem.pick.scene.frame() != problem.handoff.scene.frame() ||
      problem.pick.scene.frame() != problem.place.scene.frame() ||
      problem.pick.scene.frame() != problem.robot.initial_state.frame()) {
      return invalid_plan_result(
        "frame_mismatch", "regrasp phases and robot must share one frame");
    }
    BodyInstance const& pick_target =
      problem.pick.scene.body(problem.pick.target);
    BodyInstance const& handoff_target =
      problem.handoff.scene.body(problem.handoff.target);
    BodyInstance const& place_target =
      problem.place.scene.body(problem.place.target);
    if (
      pick_target.model().id() != handoff_target.model().id() ||
      pick_target.model().id() != place_target.model().id()) {
      return invalid_plan_result(
        "target_model_mismatch",
        "regrasp phase targets must represent the same body model");
    }
    if (problem.pick_grasps.empty() || problem.place_grasps.empty()) {
      return invalid_plan_result(
        "missing_grasps",
        "regrasp planning requires pick-side and place-side grasps");
    }
    if (
      !std::all_of(
        problem.pick_grasps.begin(), problem.pick_grasps.end(),
        valid_grasp_candidate) ||
      !std::all_of(
        problem.place_grasps.begin(), problem.place_grasps.end(),
        valid_grasp_candidate)) {
      return invalid_plan_result(
        "invalid_grasp", "regrasp candidates must be finite");
    }

    planner_clock_t::time_point const total_start = planner_clock_t::now();
    planner_clock_t::time_point const pose_start = planner_clock_t::now();
    regrasp_pose_result_t const poses = generate_regrasp_poses(
      regrasp_pose_problem_t {
        .body_model = pick_target.modelPtr(),
        .frame_from_body_pick = pick_target.frameFromBody(),
        .frame_from_body_place = place_target.frameFromBody(),
        .handoff_position = problem.handoff_position,
      },
      config);
    if (poses.status != solve_status_e::success) {
      plan_result_t result {
        .status = poses.status,
        .candidates = {},
        .selected_index = std::nullopt,
        .failure = poses.failure,
        .timings = {},
      };
      result.timings.grasp_generation_seconds = elapsed_seconds(pose_start);
      result.timings.total_seconds = elapsed_seconds(total_start);
      return result;
    }

    plan_result_t result {
      .status = solve_status_e::infeasible,
      .candidates = {},
      .selected_index = std::nullopt,
      .failure =
        {
          .code = "regrasp_motion_infeasible",
          .message = "no stable pose and grasp pair produced a feasible motion",
          .retryable = true,
        },
      .timings = {},
    };
    result.timings.grasp_generation_seconds = elapsed_seconds(pose_start);
    result.timings.grasp_candidates =
      problem.pick_grasps.size() + problem.place_grasps.size();
    planner_clock_t::time_point const motion_start = planner_clock_t::now();
    if (config.motion_batch_solver) {
      solve_handoffs_batched(result, problem, poses.poses, config, trace);
    } else {
      solve_handoffs_in_turn(result, problem, poses.poses, config, trace);
    }
    result.timings.trajectory_optimization_seconds =
      elapsed_seconds(motion_start);
    result.timings.total_seconds = elapsed_seconds(total_start);
    return result;
  }

}  // namespace stacking_core
