#include <stacking_core/collision.hpp>
#include <stacking_core/planner/inverse_kinematics.hpp>
#include <stacking_core/planner/motion.hpp>

#include "collision_alm.hpp"
#include "motion_detail.hpp"
#include "parallel.hpp"
#include "profile_timer.hpp"

#include <Eigen/Cholesky>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stacking_core {
  namespace {

    using planner_detail::collision_alm_state_t;
    using planner_detail::collision_key_t;
    using motion_detail::grasped_collision_boundary;
    using motion_detail::joint_bounds_t;
    using motion_detail::make_joint_bounds;
    using motion_detail::path_evaluation_t;
    using motion_detail::planning_mode_e;
    using motion_detail::segment_lane_t;
    using motion_detail::scene_bounds_t;
    using motion_detail::segment_result_t;
    using motion_detail::segment_setup_t;
    using motion_detail::solver_context_t;

    constexpr int bt_max = 20;
    constexpr Scalar bt_shrink = 0.5;
    constexpr Scalar bt_grow = 1.5;

    struct moving_body_t {
      BodyInstance body;
      Matrix6X jac;
    };

    struct collision_constraint_t {
      Scalar violation;
      Eigen::RowVectorXd d_gap;
    };



    double* profile_field(
      solver_context_t const& context, double motion_profile_t::* field) {
      return context.profile == nullptr ? nullptr : &(context.profile->*field);
    }

    KinematicSnapshot profiled_kinematics(
      solver_context_t const& context, KinematicState const& state) {
      detail::ProfileTimer const timer {
        profile_field(context, &motion_profile_t::kinematics_seconds)};
      return forward_kinematics(state);
    }

    inverse_kinematics_result_t profiled_ik(
      solver_context_t const& context, inverse_kinematics_problem_t const& problem,
      inverse_kinematics_config_t const& config) {
      if (context.profile != nullptr) {
        ++context.profile->ik_solves;
      }
      detail::ProfileTimer const timer {
        profile_field(context, &motion_profile_t::ik_seconds)};
      return solve_inverse_kinematics(problem, config);
    }

    motion_result_t invalid_result(std::string code, std::string message) {
      return motion_result_t {
        .status = solve_status_e::invalid_problem,
        .trajectory = {},
        .solver = {},
        .failure =
          {
            .code = std::move(code),
            .message = std::move(message),
            .retryable = false,
          },
      };
    }

    bool valid_config(motion_planning_config_t const& config) {
      return std::isfinite(config.smooth_weight) &&
        config.smooth_weight > 0.0 && std::isfinite(config.boundary_weight) &&
        config.boundary_weight > 0.0 &&
        std::isfinite(config.collision_weight) &&
        config.collision_weight >= 0.0 &&
        std::isfinite(config.joint_limit_weight) &&
        config.joint_limit_weight >= 0.0 &&
        std::isfinite(config.smooth_boundary_alpha) &&
        std::isfinite(config.swing_smoothness_scale) &&
        config.swing_smoothness_scale > 0.0 &&
        std::isfinite(config.collision_margin) &&
        config.collision_margin >= 0.0 &&
        std::isfinite(config.plane_feasibility_margin) &&
        std::isfinite(config.joint_limit_margin) &&
        config.joint_limit_margin >= 0.0 &&
        std::isfinite(config.grasped_boundary_pos_scale) &&
        config.grasped_boundary_pos_scale > 0.0 &&
        std::isfinite(config.grasped_boundary_rot_scale) &&
        config.grasped_boundary_rot_scale > 0.0 &&
        std::isfinite(config.target_collision_tol) &&
        config.target_collision_tol >= 0.0 && std::isfinite(config.step_size) &&
        std::isfinite(config.collision_penetration_clamp) &&
        config.collision_alm_max_iters > 0 &&
        std::isfinite(config.collision_alm_beta_init) &&
        std::isfinite(config.collision_alm_beta_increase) &&
        config.collision_alm_beta_increase >= 1.0 &&
        std::isfinite(config.collision_alm_tol) && config.collision_alm_tol >= 0.0 &&
        (!config.collision_alm_enabled || config.collision_alm_beta_init > 0.0 ||
         config.collision_weight > 0.0) &&
        config.step_size > 0.0 && config.max_iters > 0 &&
        std::isfinite(config.tol) && config.tol > 0.0 &&
        config.ik_max_iters > 0 && std::isfinite(config.ik_tol) &&
        config.ik_tol > 0.0;
    }


    Eigen::VectorXd clamp(
      Eigen::VectorXd positions, joint_bounds_t const& bounds) {
      return positions.cwiseMin(bounds.upper).cwiseMax(bounds.lower);
    }

    Eigen::VectorXd wrapped_difference(
      Eigen::VectorXd const& to, Eigen::VectorXd const& from,
      joint_bounds_t const& bounds) {
      Eigen::VectorXd diff = to - from;
      for (Eigen::Index i = 0; i < diff.size(); ++i) {
        if (bounds.full_revolution[static_cast<std::size_t>(i)]) {
          diff(i) -= 2.0 * std::numbers::pi *
            std::round(diff(i) / (2.0 * std::numbers::pi));
        }
      }
      return diff;
    }

    Eigen::VectorXd normalize_goal_branch(
      Eigen::VectorXd goal, Eigen::VectorXd const& ref,
      joint_bounds_t const& bounds, bool preserve_branch) {
      if (preserve_branch) {
        return goal;
      }
      for (Eigen::Index i = 0; i < goal.size(); ++i) {
        if (!bounds.full_revolution[static_cast<std::size_t>(i)]) {
          continue;
        }
        Scalar const diff = goal(i) - ref(i);
        Scalar const candidate = ref(i) + diff -
          2.0 * std::numbers::pi * std::round(diff / (2.0 * std::numbers::pi));
        if (candidate >= bounds.lower(i) && candidate <= bounds.upper(i)) {
          goal(i) = candidate;
        }
      }
      return goal;
    }

    Matrix6X body_pose_jacobian(
      KinematicSnapshot const& snapshot, LinkId link,
      pose_t const& link_from_body) {
      Matrix6X const& J_link = snapshot.linkJacobian(link);
      pose_t const& frame_from_link = snapshot.frameFromLink(link);
      pose_t const frame_from_body = compose(frame_from_link, link_from_body);
      Vector3 const offset =
        frame_from_link.orientation * link_from_body.position;
      Matrix6X J = J_link;
      J.topRows<3>() -= skew(offset) * J_link.bottomRows<3>();
      J.bottomRows<3>() =
        frame_from_body.orientation.toRotationMatrix().transpose() *
        J_link.bottomRows<3>();
      return J;
    }

    pose_t tool_pose(
      KinematicSnapshot const& snapshot, motion_robot_t const& robot) {
      return compose(
        snapshot.frameFromLink(robot.tool_link), robot.link_from_tool);
    }

    pose_t interpolation_pose(
      KinematicSnapshot const& snapshot, motion_robot_t const& robot,
      LinkId link) {
      if (link == robot.tool_link) {
        return tool_pose(snapshot, robot);
      }
      return snapshot.frameFromLink(link);
    }

    Matrix6X hybrid_tool_jacobian(
      KinematicSnapshot const& snapshot, motion_robot_t const& robot) {
      return body_pose_jacobian(
        snapshot, robot.tool_link, robot.link_from_tool);
    }

    Vector3 orientation_error(
      Quaternion const& target, Quaternion const& achieved) {
      Matrix3 const R_error =
        (target.conjugate() * achieved).toRotationMatrix();
      Matrix3 const skew_error = R_error - R_error.transpose();
      return 0.5 *
        Vector3 {-skew_error(1, 2), skew_error(0, 2), -skew_error(0, 1)};
    }

    std::optional<Eigen::VectorXd> resolve_goal(
      solver_context_t const& context, Eigen::VectorXd const& initial,
      motion_goal_t const& goal, LinkId& interpolation_link,
      bool& interpolate_tool_frame, planner_failure_t& failure) {
      KinematicModel const& model = context.robot.initial_state.model();
      if (auto const* joint_goal = std::get_if<joint_goal_t>(&goal)) {
        interpolation_link = context.robot.tool_link;
        interpolate_tool_frame = true;
        if (
          joint_goal->positions.size() != initial.size() ||
          !joint_goal->positions.allFinite()) {
          failure = planner_failure_t {
            .code = "invalid_joint_goal",
            .message = "motion joint goal must match the model DoF count",
            .retryable = false,
          };
          return std::nullopt;
        }
        Eigen::VectorXd result = normalize_goal_branch(
          joint_goal->positions, initial, context.bounds,
          joint_goal->preserve_branch);
        if (!model.positionsWithinLimits(result)) {
          failure = planner_failure_t {
            .code = "goal_out_of_joint_limits",
            .message = "motion joint goal violates a joint limit",
            .retryable = false,
          };
          return std::nullopt;
        }
        return result;
      }

      auto const& link_goal = std::get<link_pose_goal_t>(goal);
      interpolation_link = link_goal.link;
      interpolate_tool_frame = false;
      if (
        model.findLink(link_goal.link) == nullptr ||
        !is_valid(link_goal.frame_from_link)) {
        failure = planner_failure_t {
          .code = "invalid_link_goal",
          .message = "motion link goal must reference a valid link and pose",
          .retryable = false,
        };
        return std::nullopt;
      }
      KinematicState state = context.robot.initial_state;
      state.setPositions(initial);
      inverse_kinematics_initialization_e initialization =
        inverse_kinematics_initialization_e::swing;
      if (context.robot.ik_initializer) {
        std::optional<Eigen::VectorXd> const seed =
          context.robot.ik_initializer(
            state, link_goal.link, link_goal.frame_from_link);
        if (
          seed.has_value() && seed->size() == initial.size() &&
          seed->allFinite()) {
          state.setPositions(*seed);
          initialization = inverse_kinematics_initialization_e::provided;
        }
      }
      inverse_kinematics_result_t const ik = profiled_ik(
        context,
        inverse_kinematics_problem_t {
          .initial_state = state,
          .link = link_goal.link,
          .frame_from_link = link_goal.frame_from_link,
          .position_only = false,
        },
        inverse_kinematics_config_t {
          .max_iters = context.config.ik_max_iters,
          .tol = context.config.ik_tol,
          .initialization = initialization,
        });
      if (ik.status != solve_status_e::success) {
        failure = planner_failure_t {
          .code = "waypoint_ik_failed",
          .message = "motion waypoint could not be resolved by IK",
          .retryable = true,
        };
        return std::nullopt;
      }
      return ik.positions;
    }

    std::vector<Eigen::VectorXd> initialize_path(
      solver_context_t const& context, Eigen::VectorXd const& q_init,
      Eigen::VectorXd const& q_goal, LinkId interpolation_link, int steps,
      bool workspace_init, bool interpolate_tool_frame) {
      std::vector<Eigen::VectorXd> path(static_cast<std::size_t>(steps));
      path.front() = q_init;
      path.back() = q_goal;
      if (!workspace_init) {
        for (int t = 1; t < steps - 1; ++t) {
          Scalar const s = static_cast<Scalar>(t) / (steps - 1);
          path[static_cast<std::size_t>(t)] =
            clamp(q_init + s * (q_goal - q_init), context.bounds);
        }
        return path;
      }

      KinematicState state = context.robot.initial_state;
      state.setPositions(q_init);
      KinematicSnapshot const snapshot_init = forward_kinematics(state);
      pose_t const pose_init = interpolate_tool_frame
        ? interpolation_pose(snapshot_init, context.robot, interpolation_link)
        : snapshot_init.frameFromLink(interpolation_link);
      state.setPositions(q_goal);
      KinematicSnapshot const snapshot_goal = forward_kinematics(state);
      pose_t const pose_goal = interpolate_tool_frame
        ? interpolation_pose(snapshot_goal, context.robot, interpolation_link)
        : snapshot_goal.frameFromLink(interpolation_link);
      Eigen::VectorXd const q_per_step =
        (q_goal - q_init).cwiseAbs() / (steps - 1);
      for (int t = 1; t < steps - 1; ++t) {
        Scalar const s = static_cast<Scalar>(t) / (steps - 1);
        pose_t const target {
          (1.0 - s) * pose_init.position + s * pose_goal.position,
          pose_init.orientation.slerp(s, pose_goal.orientation),
        };
        state.setPositions(path[static_cast<std::size_t>(t - 1)]);
        pose_t const link_target = interpolate_tool_frame
          ? compose(target, inverse(context.robot.link_from_tool))
          : target;
        inverse_kinematics_initialization_e initialization =
          inverse_kinematics_initialization_e::swing;
        if (context.robot.ik_initializer) {
          std::optional<Eigen::VectorXd> const seed =
            context.robot.ik_initializer(
              state, interpolation_link, link_target);
          if (
            seed.has_value() && seed->size() == q_init.size() &&
            seed->allFinite()) {
            state.setPositions(*seed);
            initialization = inverse_kinematics_initialization_e::provided;
          }
        }
        inverse_kinematics_result_t const ik = profiled_ik(
          context,
          inverse_kinematics_problem_t {
            .initial_state = state,
            .link = interpolation_link,
            .frame_from_link = link_target,
            .position_only = false,
          },
          inverse_kinematics_config_t {
            .max_iters = context.config.ik_max_iters,
            .tol = context.config.ik_tol,
            .initialization = initialization,
          });
        Eigen::VectorXd const q_linear = q_init + s * (q_goal - q_init);
        bool use_ik = ik.status == solve_status_e::success;
        if (use_ik && context.mode == planning_mode_e::grasped) {
          Eigen::VectorXd const jump =
            (ik.positions - path[static_cast<std::size_t>(t - 1)]).cwiseAbs();
          for (Eigen::Index j = 0; j < jump.size(); ++j) {
            if (jump(j) > std::max(5.0 * q_per_step(j), Scalar {0.25})) {
              use_ik = false;
              break;
            }
          }
        }
        path[static_cast<std::size_t>(t)] =
          clamp(use_ik ? ik.positions : q_linear, context.bounds);
      }
      return path;
    }

    std::vector<moving_body_t> moving_bodies(
      solver_context_t const& context, KinematicSnapshot const& kinematics) {
      std::vector<moving_body_t> result;
      result.reserve(
        context.robot.collision_bodies.size() +
        (context.attachment.has_value() ? 1U : 0U));
      for (motion_link_body_t const& binding : context.robot.collision_bodies) {
        pose_t const& pose = kinematics.frameFromLink(binding.link);
        result.push_back(moving_body_t {
          .body = BodyInstance {body_instance_config_t {
            .id = binding.entity,
            .model = binding.body_model,
            .frame_from_body = pose,
            .motion = {},
            .mobility = mobility_e::kinematic,
          }},
          .jac = body_pose_jacobian(kinematics, binding.link, pose_t {}),
        });
      }
      if (context.attachment.has_value()) {
        attachment_t const& attachment = *context.attachment;
        BodyInstance const& source = context.scene.body(attachment.body);
        result.push_back(moving_body_t {
          .body = BodyInstance {body_instance_config_t {
            .id = attachment.body,
            .model = source.modelPtr(),
            .frame_from_body = compose(
              kinematics.frameFromLink(attachment.link),
              attachment.link_from_body),
            .motion = {},
            .mobility = mobility_e::kinematic,
          }},
          .jac = body_pose_jacobian(
            kinematics, attachment.link, attachment.link_from_body),
        });
      }
      return result;
    }

    // Every scene geometry's frame-space bounds; scene bodies do not move
    // during a motion call.
    scene_bounds_t make_scene_bounds(SceneView const& scene) {
      scene_bounds_t out;
      for (EntityId id : scene.entityIds()) {
        BodyInstance const& body = scene.body(id);
        std::vector<BoundingVolume>& bounds = out[id];
        for (std::size_t i = 0; i < body.model().geometryCount(); ++i) {
          Geometry const& geometry = body.model().geometry(i);
          bounds.push_back(transformed(
            geometry.boundingVolume(), body.frameFromGeometry(geometry.id())));
        }
      }
      return out;
    }

    void add_collision_terms(
      solver_context_t const& context, KinematicSnapshot const& kinematics,
      int t, int steps, Scalar dt, Scalar& cost,
      Eigen::Ref<Eigen::VectorXd> grad, path_evaluation_t& evaluation,
      collision_alm_state_t const* alm) {
      std::vector<moving_body_t> moving = moving_bodies(context, kinematics);
      if (moving.empty()) {
        return;
      }

      std::unordered_map<EntityId, Matrix6X const*> jac_by_entity;
      std::unordered_map<EntityId, std::size_t> moving_index;
      for (std::size_t i = 0; i < moving.size(); ++i) {
        jac_by_entity.emplace(moving[i].body.id(), &moving[i].jac);
        moving_index.emplace(moving[i].body.id(), i);
      }
      std::vector<EntityId> obstacle_ids;
      for (EntityId id : context.scene.entityIds()) {
        if (context.attachment.has_value() && id == context.attachment->body) {
          continue;
        }
        obstacle_ids.push_back(id);
      }
      auto body_of = [&](EntityId id) -> BodyInstance const& {
        auto const it = moving_index.find(id);
        return it != moving_index.end() ? moving[it->second].body
                                        : context.scene.body(id);
      };
      std::vector<std::vector<BoundingVolume>> moving_bounds(moving.size());
      auto bounds_of = [&](EntityId id) -> std::vector<BoundingVolume> const& {
        auto const it = moving_index.find(id);
        if (it == moving_index.end()) {
          return context.scene_bounds.at(id);
        }
        std::vector<BoundingVolume>& bounds = moving_bounds[it->second];
        if (bounds.empty()) {
          BodyInstance const& body = moving[it->second].body;
          for (std::size_t i = 0; i < body.model().geometryCount(); ++i) {
            Geometry const& geometry = body.model().geometry(i);
            bounds.push_back(transformed(
              geometry.boundingVolume(), body.frameFromGeometry(geometry.id())));
          }
        }
        return bounds;
      };
      // Only geometries without a diffable feature need a shared snapshot.
      std::shared_ptr<SceneSnapshot const> snapshot;
      auto contact_snapshot = [&]() -> SceneSnapshot const& {
        if (snapshot == nullptr) {
          std::vector<BodyInstance> bodies;
          for (moving_body_t const& value : moving) {
            bodies.push_back(value.body);
          }
          for (EntityId id : obstacle_ids) {
            bodies.push_back(context.scene.body(id));
          }
          snapshot = std::make_shared<SceneSnapshot>(scene_snapshot_config_t {
            .frame = context.scene.frame(),
            .bodies = std::move(bodies),
          });
        }
        return *snapshot;
      };

      std::vector<collision_body_pair_t> body_pairs;
      for (moving_body_t const& value : moving) {
        bool const is_target = context.attachment.has_value() &&
          value.body.id() == context.attachment->body;
        if (
          is_target &&
          !(t >= grasped_collision_boundary &&
            (t <= steps - grasped_collision_boundary || t == steps - 1))) {
          continue;
        }
        for (EntityId obstacle : obstacle_ids) {
          body_pairs.push_back(
            collision_body_pair_t {value.body.id(), obstacle});
        }
      }
      body_pairs.insert(
        body_pairs.end(), context.robot.self_collision_pairs.begin(),
        context.robot.self_collision_pairs.end());

      // One PHR constraint on the representative (deepest) feature of each
      // body pair, plus a clearance term on every geometry feature, as in
      // legacy process_pair. Stable entity IDs replace its gripper-side IDs.
      // Geometry pairs follow brute_force_middle_phase.
      std::map<collision_key_t, collision_constraint_t> constraints;
      for (collision_body_pair_t const& body_pair : body_pairs) {
        BodyInstance const& first_body = body_of(body_pair.first);
        BodyInstance const& second_body = body_of(body_pair.second);
        collision_key_t const key {
          t, std::min(body_pair.first, body_pair.second),
          std::max(body_pair.first, body_pair.second)};
        bool const free_key = alm == nullptr || alm->multiplier(key) == 0.0;
        for (std::size_t i = 0; i < first_body.model().geometryCount(); ++i) {
          Geometry const& first_geometry = first_body.model().geometry(i);
          for (std::size_t j = 0; j < second_body.model().geometryCount(); ++j) {
            Geometry const& second_geometry = second_body.model().geometry(j);
            if (!supports_collision_pair(first_geometry.type(), second_geometry.type())) {
              continue;
            }
            collision_pair_t const pair {
              .first = {.entity = first_body.id(), .geometry = first_geometry.id()},
              .second = {.entity = second_body.id(), .geometry = second_geometry.id()},
            };
            bool const involves_plane =
              first_geometry.type() == geometry_type_e::plane ||
              second_geometry.type() == geometry_type_e::plane;
            Scalar feasibility_margin =
              involves_plane ? context.config.plane_feasibility_margin : 0.0;
            bool const involves_target = context.attachment.has_value() &&
              (pair.first.entity == context.attachment->body ||
               pair.second.entity == context.attachment->body);
            if (involves_target && !involves_plane) {
              feasibility_margin = -context.config.target_collision_tol;
            }
            // A pair whose bounds prove it farther than both margins adds
            // exactly zero: no clearance penalty, no recorded violation, and,
            // with a zero multiplier, no PHR term or multiplier update. Pairs
            // of keys with a positive multiplier are kept, because their PHR
            // term holds the constant -lambda^2 / (2 beta).
            if (
              free_key &&
              !bounds_may_intersect(
                first_geometry, first_body, bounds_of(pair.first.entity)[i],
                second_geometry, second_body, bounds_of(pair.second.entity)[j],
                std::max(context.config.collision_margin, feasibility_margin))) {
              if (context.profile != nullptr) {
                ++context.profile->culled_pairs;
              }
              continue;
            }
            if (context.profile != nullptr) {
              ++context.profile->geometry_pairs;
            }
            auto record_violation = [&](Scalar gap) {
              Scalar const violation = feasibility_margin - gap;
              if (violation > evaluation.max_collision_violation) {
                evaluation.max_collision_violation = violation;
                evaluation.collision_first = pair.first.entity;
                evaluation.collision_second = pair.second.entity;
                evaluation.collision_sample = t;
                evaluation.collision_gap = gap;
                evaluation.collision_margin = feasibility_margin;
              }
            };
            auto record_constraint = [&](Scalar gap, Eigen::RowVectorXd d_gap) {
              if (alm == nullptr) {
                return;
              }
              Scalar const c = feasibility_margin - gap;
              auto const it = constraints.find(key);
              if (it == constraints.end() || c > it->second.violation) {
                constraints.insert_or_assign(
                  key, collision_constraint_t {c, std::move(d_gap)});
              }
            };

            diffable_contact_feature_t feature;
            try {
              feature = compute_diffable_contact(
                first_body, first_geometry.id(), second_body, second_geometry.id());
            } catch (std::invalid_argument const&) {
              contact_feature_t const contact = compute_contact(contact_snapshot(), pair);
              record_violation(contact.gap);
              record_constraint(contact.gap, Eigen::RowVectorXd::Zero(grad.size()));
              continue;
            }
            Scalar const penetration =
              std::max(context.config.collision_margin - feature.gap, Scalar {0.0});
            Scalar const clamp = context.config.collision_penetration_clamp;
            Scalar const pen_grad = clamp > 0.0 ? std::min(penetration, clamp) : penetration;
            Scalar const pen_cost = pen_grad * (penetration - 0.5 * pen_grad);
            Scalar const weight = dt * context.config.collision_weight *
              (alm != nullptr ? 0.1 : 1.0);
            cost += weight * pen_cost;
            Eigen::RowVectorXd d_gap = Eigen::RowVectorXd::Zero(grad.size());
            auto const first = jac_by_entity.find(pair.first.entity);
            if (first != jac_by_entity.end()) {
              d_gap += feature.d_gap.leftCols<6>() * *first->second;
            }
            auto const second = jac_by_entity.find(pair.second.entity);
            if (second != jac_by_entity.end()) {
              d_gap += feature.d_gap.rightCols<6>() * *second->second;
            }
            grad -= weight * pen_grad * d_gap.transpose();

            record_violation(feature.gap);
            record_constraint(feature.gap, std::move(d_gap));
          }
        }
      }
      for (auto const& [key, constraint] : constraints) {
        auto const term = planner_detail::collision_alm_term(
          alm->multiplier(key), alm->beta, constraint.violation);
        cost += term.cost;
        grad -= term.d_violation * constraint.d_gap.transpose();
        evaluation.collision_violations.emplace(key, constraint.violation);
      }
    }

    path_evaluation_t evaluate_path(
      solver_context_t const& context, std::vector<Eigen::VectorXd> const& path,
      Eigen::VectorXd const& q_init, Eigen::VectorXd const& q_goal,
      pose_t const& tool_goal, collision_alm_state_t const* alm = nullptr) {
      if (context.profile != nullptr) {
        ++context.profile->evaluations;
      }
      int const steps = static_cast<int>(path.size());
      int const dof = static_cast<int>(q_init.size());
      Scalar const dt = 1.0 / steps;
      Scalar const T_half = std::max(1.0, (steps - 1) * 0.5);
      auto smooth_weight = [&](int i) {
        Scalar const dist = std::min(i, steps - 2 - i);
        return dt * context.config.smooth_weight *
          std::exp(
                 context.config.smooth_boundary_alpha * (1.0 - dist / T_half));
      };

      path_evaluation_t result;
      result.grad = Eigen::VectorXd::Zero(steps * dof);
      auto grad_at = [&](int t) { return result.grad.segment(t * dof, dof); };

      Eigen::VectorXd const dq_start =
        wrapped_difference(q_init, path.front(), context.bounds);
      result.cost +=
        0.5 * context.config.boundary_weight * dq_start.squaredNorm();
      grad_at(0) -= context.config.boundary_weight * dq_start;
      for (int t = 0; t < steps - 1; ++t) {
        Eigen::VectorXd const dq = wrapped_difference(
          path[static_cast<std::size_t>(t + 1)],
          path[static_cast<std::size_t>(t)], context.bounds);
        Eigen::VectorXd weighted = dq;
        if (weighted.size() > 0) {
          weighted(0) *= context.config.swing_smoothness_scale;
        }
        Scalar const weight = smooth_weight(t);
        result.cost += 0.5 * weight * dq.dot(weighted);
        grad_at(t) -= weight * weighted;
        grad_at(t + 1) += weight * weighted;
      }
      if (context.mode == planning_mode_e::free) {
        Eigen::VectorXd const dq_goal =
          wrapped_difference(q_goal, path.back(), context.bounds);
        result.cost +=
          0.5 * context.config.boundary_weight * dq_goal.squaredNorm();
        grad_at(steps - 1) -= context.config.boundary_weight * dq_goal;
      }

      KinematicState state = context.robot.initial_state;
      for (int t = 0; t < steps; ++t) {
        Eigen::VectorXd const& q = path[static_cast<std::size_t>(t)];
        for (Eigen::Index j = 0; j < q.size(); ++j) {
          if (
            !std::isfinite(context.bounds.lower(j)) ||
            !std::isfinite(context.bounds.upper(j))) {
            continue;
          }
          Scalar const upper = std::max(
            q(j) - context.bounds.upper(j) + context.config.joint_limit_margin,
            Scalar {0.0});
          Scalar const lower = std::max(
            context.bounds.lower(j) + context.config.joint_limit_margin - q(j),
            Scalar {0.0});
          Scalar const violation = upper + lower;
          result.cost += 0.5 * dt * context.config.joint_limit_weight *
            violation * violation;
          grad_at(t)(j) +=
            dt * context.config.joint_limit_weight * (upper - lower);
        }

        state.setPositions(q);
        KinematicSnapshot const snapshot = profiled_kinematics(context, state);
        if (context.mode == planning_mode_e::grasped && t == steps - 1) {
          pose_t const achieved = tool_pose(snapshot, context.robot);
          Vector6 error = Vector6::Zero();
          error.head<3>() = context.config.grasped_boundary_pos_scale *
            (achieved.position - tool_goal.position);
          error.tail<3>() = context.config.grasped_boundary_rot_scale *
            orientation_error(tool_goal.orientation, achieved.orientation);
          Matrix6X J = hybrid_tool_jacobian(snapshot, context.robot);
          J.topRows<3>() *= context.config.grasped_boundary_pos_scale;
          J.bottomRows<3>() *= context.config.grasped_boundary_rot_scale;
          result.cost +=
            0.5 * context.config.boundary_weight * error.squaredNorm();
          grad_at(t) += context.config.boundary_weight * J.transpose() * error;
        }
        detail::ProfileTimer const timer {
          profile_field(context, &motion_profile_t::collision_seconds)};
        add_collision_terms(
          context, snapshot, t, steps, dt, result.cost, grad_at(t),
          result, alm);
      }
      return result;
    }

    segment_setup_t setup_segment(
      solver_context_t const& context, Eigen::VectorXd const& q_init,
      Eigen::VectorXd const& q_goal, LinkId interpolation_link, int steps,
      bool workspace_init, bool interpolate_tool_frame) {
      segment_setup_t setup;
      setup.path = initialize_path(
        context, q_init, q_goal, interpolation_link, steps, workspace_init,
        interpolate_tool_frame);
      setup.q_init = q_init;
      setup.q_goal = q_goal;
      KinematicState goal_state = context.robot.initial_state;
      goal_state.setPositions(q_goal);
      setup.tool_goal = tool_pose(forward_kinematics(goal_state), context.robot);
      return setup;
    }

    // The final, multiplier-free evaluation of an optimized path, and the
    // feasibility check and target poses of its segment.
    segment_result_t finish_segment_path(
      solver_context_t const& context, segment_setup_t const& setup,
      std::vector<Eigen::VectorXd> path, int iters, bool converged,
      Scalar path_change) {
      int const steps = static_cast<int>(path.size());
      path_evaluation_t const path_eval =
        evaluate_path(context, path, setup.q_init, setup.q_goal, setup.tool_goal);
      bool feasible = path_eval.max_collision_violation <= 0.0;
      KinematicModel const& model = context.robot.initial_state.model();
      for (Eigen::VectorXd const& q : path) {
        feasible = feasible && model.positionsWithinLimits(q);
      }
      std::ostringstream failure_detail;
      if (!feasible) {
        failure_detail << "optimized motion violates a collision or joint constraint";
        if (path_eval.max_collision_violation > 0.0) {
          failure_detail << "; collision entities="
                         << path_eval.collision_first.value() << ","
                         << path_eval.collision_second.value()
                         << " sample=" << path_eval.collision_sample
                         << " gap_m=" << path_eval.collision_gap
                         << " required_gap_m=" << path_eval.collision_margin
                         << " violation_m=" << path_eval.max_collision_violation;
        }
        for (std::size_t t = 0; t < path.size(); ++t) {
          if (model.positionsWithinLimits(path[t])) {
            continue;
          }
          for (std::size_t j = 0; j < model.jointCount(); ++j) {
            auto const& joint = model.joint(j);
            if (!joint.limit.has_value()) {
              continue;
            }
            Scalar const position = model.jointPosition(joint.id, path[t]);
            if (position < joint.limit->lower || position > joint.limit->upper) {
              failure_detail << "; joint=" << joint.id.value()
                             << " sample=" << t << " position=" << position
                             << " lower=" << joint.limit->lower
                             << " upper=" << joint.limit->upper;
            }
          }
          break;
        }
      }
      std::vector<std::optional<pose_t>> target_path(
        static_cast<std::size_t>(steps));
      if (context.attachment.has_value()) {
        KinematicState state = context.robot.initial_state;
        for (int t = 0; t < steps; ++t) {
          state.setPositions(path[static_cast<std::size_t>(t)]);
          KinematicSnapshot const snapshot = forward_kinematics(state);
          target_path[static_cast<std::size_t>(t)] = compose(
            snapshot.frameFromLink(context.attachment->link),
            context.attachment->link_from_body);
        }
      }

      return segment_result_t {
        .path = std::move(path),
        .target_path = std::move(target_path),
        .solver = {
          .iters = iters,
          .converged = converged,
          .objective = path_eval.cost,
          .grad_norm = path_change,
        },
        .feasible = feasible,
        .failure = feasible
          ? planner_failure_t {}
          : planner_failure_t {
              .code = "collision_or_joint_limit",
              .message = failure_detail.str(),
              .retryable = true,
            },
      };
    }

    segment_result_t solve_segment(
      solver_context_t const& context, segment_setup_t setup) {
      motion_detail::segment_lane_t lane =
        motion_detail::start_segment_lane(setup.path, context.config, context.mode);
      while (
        lane.phase != motion_detail::segment_lane_t::phase_e::final &&
        lane.phase != motion_detail::segment_lane_t::phase_e::done) {
        if (
          lane.phase == motion_detail::segment_lane_t::phase_e::round &&
          context.profile != nullptr) {
          ++context.profile->alm_rounds;
        }
        motion_detail::advance_segment_lane(
          lane,
          evaluate_path(
            context, motion_detail::segment_lane_path(lane), setup.q_init,
            setup.q_goal, setup.tool_goal, motion_detail::segment_lane_alm(lane)),
          context.config, context.bounds);
      }
      return finish_segment_path(
        context, setup, std::move(lane.path), lane.iters, lane.converged,
        lane.path_change);
    }

    std::optional<motion_result_t> validate_motion(
      SceneView const& scene, motion_robot_t const& robot,
      std::span<motion_waypoint_t const> waypoints,
      motion_planning_config_t const& config,
      std::optional<attachment_t> const& attachment) {
      if (!valid_config(config)) {
        return invalid_result(
          "invalid_config", "motion-planning configuration is invalid");
      }
      KinematicModel const& model = robot.initial_state.model();
      if (
        robot.initial_state.frame() != scene.frame() ||
        model.findLink(robot.tool_link) == nullptr ||
        !is_valid(robot.link_from_tool)) {
        return invalid_result(
          "invalid_robot",
          "motion robot must use the scene frame and a valid tool link");
      }
      if (waypoints.empty()) {
        return invalid_result(
          "missing_waypoints",
          "motion planning requires at least one waypoint");
      }
      if (!model.positionsWithinLimits(robot.initial_state.positions())) {
        return invalid_result(
          "initial_state_out_of_joint_limits",
          "motion initial state violates a joint limit");
      }

      std::unordered_set<EntityId> collision_entities;
      for (motion_link_body_t const& binding : robot.collision_bodies) {
        if (
          model.findLink(binding.link) == nullptr || !binding.entity.valid() ||
          binding.body_model == nullptr ||
          scene.snapshot().findBody(binding.entity) != nullptr ||
          !collision_entities.emplace(binding.entity).second) {
          return invalid_result(
            "invalid_collision_binding",
            "robot collision bindings must be valid, unique, and outside the "
            "scene");
        }
      }
      if (attachment.has_value()) {
        if (
          model.findLink(attachment->link) == nullptr ||
          scene.findBody(attachment->body) == nullptr ||
          !is_valid(attachment->link_from_body)) {
          return invalid_result(
            "invalid_attachment",
            "grasped motion attachment must reference the robot and scene");
        }
      }
      for (collision_body_pair_t const& pair : robot.self_collision_pairs) {
        if (
          pair.first == pair.second ||
          !collision_entities.contains(pair.first) ||
          !collision_entities.contains(pair.second)) {
          return invalid_result(
            "invalid_self_collision_pair",
            "self-collision pairs must reference two distinct robot collision "
            "bindings");
        }
      }
      for (motion_waypoint_t const& waypoint : waypoints) {
        if (waypoint.steps < 2) {
          return invalid_result(
            "invalid_waypoint_steps",
            "each motion waypoint requires at least two trajectory samples");
        }
      }

      joint_bounds_t bounds = make_joint_bounds(model);
      if (!bounds.valid) {
        return invalid_result(
          "invalid_joint_limits", "motion model has inconsistent joint limits");
      }
      return std::nullopt;
    }

    void add_segment(motion_detail::motion_call_state_t& call, segment_result_t segment) {
      motion_result_t& result = call.result;
      result.solver.iters += segment.solver.iters;
      result.solver.converged = result.solver.converged && segment.solver.converged;
      result.solver.objective += segment.solver.objective;
      result.solver.grad_norm = std::max(result.solver.grad_norm, segment.solver.grad_norm);
      for (std::size_t i = 0; i < segment.path.size(); ++i) {
        result.trajectory.samples.push_back(trajectory_sample_t {
          .robot =
            robot_state_t {
              .positions = segment.path[i],
              .gripper_opening = call.context.robot.gripper_opening,
            },
          .frame_from_target = segment.target_path[i],
        });
      }
      if (!segment.feasible) {
        result.status = solve_status_e::infeasible;
        result.failure = std::move(segment.failure);
        call.done = true;
        return;
      }
      call.q_initial = segment.path.back();
      ++call.waypoint;
    }

    motion_result_t solve_motion(
      SceneView const& scene, motion_robot_t const& robot,
      std::span<motion_waypoint_t const> waypoints,
      motion_planning_config_t const& config, std::optional<attachment_t> attachment,
      motion_profile_t* profile) {
      motion_detail::motion_call_state_t call = motion_detail::start_motion_call(
        scene, robot, waypoints, config, std::move(attachment), profile);
      while (std::optional<segment_setup_t> setup = motion_detail::next_segment(call)) {
        add_segment(call, solve_segment(call.context, std::move(*setup)));
      }
      return std::move(call.result);
    }

  }  // namespace

  namespace motion_detail {

  joint_bounds_t make_joint_bounds(KinematicModel const& model) {
      Eigen::Index const dof =
        static_cast<Eigen::Index>(model.degreeOfFreedomCount());
      joint_bounds_t bounds {
        .lower = Eigen::VectorXd::Constant(
          dof, -std::numeric_limits<Scalar>::infinity()),
        .upper = Eigen::VectorXd::Constant(
          dof, std::numeric_limits<Scalar>::infinity()),
        .full_revolution =
          std::vector<bool>(static_cast<std::size_t>(dof), false),
        .valid = true,
      };
      Eigen::VectorXd const zero = Eigen::VectorXd::Zero(dof);
      for (std::size_t i = 0; i < model.jointCount(); ++i) {
        kinematic_joint_t const& joint = model.joint(i);
        if (!joint.limit.has_value()) {
          continue;
        }
        std::optional<std::size_t> const dof_index =
          model.degreeOfFreedomIndex(joint.id);
        if (!dof_index.has_value()) {
          bounds.valid = false;
          continue;
        }
        Eigen::Index const index = static_cast<Eigen::Index>(*dof_index);
        Scalar const offset = model.jointPosition(joint.id, zero);
        Eigen::VectorXd unit = zero;
        unit(index) = 1.0;
        Scalar const multiplier = model.jointPosition(joint.id, unit) - offset;
        if (std::abs(multiplier) <= std::numeric_limits<Scalar>::epsilon()) {
          bounds.valid = false;
          continue;
        }
        Scalar lower = (joint.limit->lower - offset) / multiplier;
        Scalar upper = (joint.limit->upper - offset) / multiplier;
        if (lower > upper) {
          std::swap(lower, upper);
        }
        bounds.lower(index) = std::max(bounds.lower(index), lower);
        bounds.upper(index) = std::min(bounds.upper(index), upper);
      }
      for (Eigen::Index i = 0; i < dof; ++i) {
        bounds.valid = bounds.valid && bounds.lower(i) <= bounds.upper(i);
        bounds.full_revolution[static_cast<std::size_t>(i)] =
          std::isfinite(bounds.lower(i)) && std::isfinite(bounds.upper(i)) &&
          bounds.upper(i) - bounds.lower(i) >= 2.0 * std::numbers::pi - 1e-9;
      }
      return bounds;
    }

    motion_call_state_t start_motion_call(
      SceneView const& scene, motion_robot_t const& robot,
      std::span<motion_waypoint_t const> waypoints,
      motion_planning_config_t const& config, std::optional<attachment_t> attachment,
      motion_profile_t* profile) {
      std::optional<motion_result_t> invalid =
        validate_motion(scene, robot, waypoints, config, attachment);
      motion_call_state_t call {
        .context =
          {
            .scene = scene,
            .robot = robot,
            .config = config,
            .mode = attachment.has_value() ? planning_mode_e::grasped
                                           : planning_mode_e::free,
            .attachment = std::move(attachment),
            .bounds = make_joint_bounds(robot.initial_state.model()),
            .scene_bounds = invalid.has_value() ? scene_bounds_t {} : make_scene_bounds(scene),
            .profile = profile,
          },
        .waypoints = waypoints,
        .result =
          {
            .status = solve_status_e::success,
            .trajectory = {},
            .solver = {.iters = 0, .converged = true},
            .failure = {},
          },
        .waypoint = 0,
        .q_initial = robot.initial_state.positions(),
        .done = invalid.has_value(),
      };
      if (invalid.has_value()) {
        call.result = std::move(*invalid);
      }
      return call;
    }

    std::optional<segment_setup_t> next_segment(motion_call_state_t& call) {
      if (call.done || call.waypoint == call.waypoints.size()) {
        call.done = true;
        return std::nullopt;
      }
      motion_waypoint_t const& waypoint = call.waypoints[call.waypoint];
      LinkId interpolation_link;
      bool interpolate_tool_frame = false;
      planner_failure_t failure;
      std::optional<Eigen::VectorXd> const q_goal = resolve_goal(
        call.context, call.q_initial, waypoint.goal, interpolation_link,
        interpolate_tool_frame, failure);
      if (!q_goal.has_value()) {
        call.result.status = solve_status_e::infeasible;
        call.result.failure = std::move(failure);
        call.done = true;
        return std::nullopt;
      }
      bool const workspace_init = call.context.mode == planning_mode_e::grasped ||
        std::holds_alternative<link_pose_goal_t>(waypoint.goal);
      return setup_segment(
        call.context, call.q_initial, *q_goal, interpolation_link, waypoint.steps,
        workspace_init, interpolate_tool_frame);
    }

    void finish_segment(
      motion_call_state_t& call, segment_setup_t const& setup,
      std::vector<Eigen::VectorXd> path, int iters, bool converged, Scalar path_change) {
      add_segment(
        call,
        finish_segment_path(call.context, setup, std::move(path), iters, converged, path_change));
    }

    void solve_segment_in_call(motion_call_state_t& call, segment_setup_t setup) {
      add_segment(call, solve_segment(call.context, std::move(setup)));
    }

    path_evaluation_t evaluate_motion_path(
      SceneView const& scene, motion_robot_t const& robot,
      std::optional<attachment_t> const& attachment,
      motion_planning_config_t const& config,
      std::vector<Eigen::VectorXd> const& path, Eigen::VectorXd const& q_init,
      Eigen::VectorXd const& q_goal, pose_t const& tool_goal,
      planner_detail::collision_alm_state_t const* alm) {
      solver_context_t const context {
        .scene = scene,
        .robot = robot,
        .config = config,
        .mode = attachment.has_value() ? planning_mode_e::grasped : planning_mode_e::free,
        .attachment = attachment,
        .bounds = make_joint_bounds(robot.initial_state.model()),
        .scene_bounds = make_scene_bounds(scene),
        .profile = nullptr,
      };
      return evaluate_path(context, path, q_init, q_goal, tool_goal, alm);
    }


    namespace {

      bool pinned(segment_lane_t const& lane, int t) {
        return t == 0 || (lane.mode == planning_mode_e::free && t == lane.steps - 1);
      }

      // The line-search trial from y with the current step, and its terms of
      // the sufficient-decrease test.
      void make_trial(
        segment_lane_t& lane, motion_planning_config_t const& config,
        joint_bounds_t const& bounds) {
        int const steps = lane.steps;
        int const dof = static_cast<int>(lane.y.front().size());
        Eigen::MatrixXd dx = Eigen::MatrixXd::Zero(steps, dof);
        lane.grad_dot_dx = 0.0;
        for (int t = 0; t < steps; ++t) {
          if (pinned(lane, t)) {
            lane.path_new[static_cast<std::size_t>(t)] = lane.y[static_cast<std::size_t>(t)];
          } else {
            lane.path_new[static_cast<std::size_t>(t)] = clamp(
              lane.y[static_cast<std::size_t>(t)] -
                lane.alpha * lane.natural_grad.row(t).transpose(),
              bounds);
          }
          dx.row(t) = (lane.path_new[static_cast<std::size_t>(t)] -
                       lane.y[static_cast<std::size_t>(t)])
                        .transpose();
          lane.grad_dot_dx +=
            lane.eval_y.grad.segment(t * dof, dof).dot(dx.row(t).transpose());
        }
        lane.metric_norm_sq = 0.0;
        for (int t = 0; t < steps; ++t) {
          Scalar diagonal = lane.boundary_diag(t);
          if (t > 0) {
            diagonal += lane.smooth[static_cast<std::size_t>(t - 1)];
          }
          if (t < steps - 1) {
            diagonal += lane.smooth[static_cast<std::size_t>(t)];
          }
          lane.metric_norm_sq += diagonal * dx.row(t).squaredNorm();
          if (t > 0) {
            lane.metric_norm_sq -=
              lane.smooth[static_cast<std::size_t>(t - 1)] * dx.row(t).dot(dx.row(t - 1));
          }
          if (t < steps - 1) {
            lane.metric_norm_sq -=
              lane.smooth[static_cast<std::size_t>(t)] * dx.row(t).dot(dx.row(t + 1));
          }
        }
        if (dof > 0 && config.swing_smoothness_scale != 1.0) {
          for (int t = 0; t < steps - 1; ++t) {
            Scalar const delta = dx(t + 1, 0) - dx(t, 0);
            lane.metric_norm_sq += (config.swing_smoothness_scale - 1.0) *
              lane.smooth[static_cast<std::size_t>(t)] * delta * delta;
          }
        }
      }

      // Unwraps full-revolution joints along the path for the final check.
      void finalize(segment_lane_t& lane, joint_bounds_t const& bounds) {
        std::vector<Eigen::VectorXd>& path = lane.path;
        for (Eigen::Index j = 0; j < path.front().size(); ++j) {
          if (!bounds.full_revolution[static_cast<std::size_t>(j)]) {
            continue;
          }
          for (int t = 1; t < lane.steps; ++t) {
            Scalar const diff = path[static_cast<std::size_t>(t)](j) -
              path[static_cast<std::size_t>(t - 1)](j);
            path[static_cast<std::size_t>(t)](j) =
              path[static_cast<std::size_t>(t - 1)](j) + diff -
              2.0 * std::numbers::pi * std::round(diff / (2.0 * std::numbers::pi));
            path[static_cast<std::size_t>(t)] =
              clamp(path[static_cast<std::size_t>(t)], bounds);
          }
        }
        lane.phase = segment_lane_t::phase_e::final;
      }

      // Updates the multipliers and penalty after a round, then begins the
      // next round or the final check.
      void end_round(
        segment_lane_t& lane, motion_planning_config_t const& config,
        joint_bounds_t const& bounds) {
        if (!lane.alm_enabled) {
          finalize(lane, bounds);
          return;
        }
        // path_eval is the measurement at the accepted path. Trial-point
        // evaluations never mutate multipliers or the penalty parameter.
        Scalar const violation = lane.path_eval.max_collision_violation;
        lane.alm_state.update(lane.path_eval.collision_violations);
        if (
          violation <= config.collision_alm_tol ||
          lane.outer + 1 == config.collision_alm_max_iters) {
          finalize(lane, bounds);
          return;
        }
        if (violation > 0.5 * lane.prev_violation) {
          Scalar const next_beta = lane.alm_state.beta * config.collision_alm_beta_increase;
          if (!std::isfinite(next_beta)) {
            finalize(lane, bounds);
            return;
          }
          lane.alm_state.beta = next_beta;
        }
        lane.prev_violation = violation;
        ++lane.outer;
        lane.phase = segment_lane_t::phase_e::round;
      }

      // Accepts the line search's last trial: FISTA momentum with a
      // function-value restart, then the convergence test.
      void accept(
        segment_lane_t& lane, path_evaluation_t eval_new,
        motion_planning_config_t const& config, joint_bounds_t const& bounds) {
        Scalar const momentum_new =
          0.5 * (1.0 + std::sqrt(1.0 + 4.0 * lane.momentum_prev * lane.momentum_prev));
        Scalar const beta = (lane.momentum_prev - 1.0) / momentum_new;
        bool const restart = eval_new.cost > lane.path_eval.cost;
        lane.path_change = 0.0;
        for (int t = 0; t < lane.steps; ++t) {
          Eigen::VectorXd delta = wrapped_difference(
            lane.path_new[static_cast<std::size_t>(t)],
            lane.path[static_cast<std::size_t>(t)], bounds);
          lane.path_change = std::max(lane.path_change, delta.cwiseAbs().maxCoeff());
          if (pinned(lane, t) || restart) {
            lane.y[static_cast<std::size_t>(t)] = lane.path_new[static_cast<std::size_t>(t)];
          } else {
            lane.y[static_cast<std::size_t>(t)] = clamp(
              lane.path_new[static_cast<std::size_t>(t)] + beta * delta, bounds);
          }
        }
        lane.momentum_prev = restart ? 1.0 : momentum_new;
        lane.path = lane.path_new;
        lane.path_eval = std::move(eval_new);
        ++lane.iters;
        ++lane.iter;
        if (lane.path_change < config.tol) {
          lane.converged = true;
          end_round(lane, config, bounds);
        } else if (lane.iter == config.max_iters) {
          end_round(lane, config, bounds);
        } else {
          lane.phase = segment_lane_t::phase_e::point;
        }
      }

    }  // namespace

    segment_lane_t start_segment_lane(
      std::vector<Eigen::VectorXd> path, motion_planning_config_t const& config,
      planning_mode_e mode) {
      segment_lane_t lane;
      int const steps = static_cast<int>(path.size());
      lane.steps = steps;
      lane.mode = mode;
      Scalar const dt = 1.0 / steps;
      Scalar const T_half = std::max(1.0, (steps - 1) * 0.5);
      for (int i = 0; i + 1 < steps; ++i) {
        Scalar const dist = std::min(i, steps - 2 - i);
        lane.smooth.push_back(
          dt * config.smooth_weight *
          std::exp(config.smooth_boundary_alpha * (1.0 - dist / T_half)));
      }
      auto smooth_weight = [&](int i) { return lane.smooth[static_cast<std::size_t>(i)]; };
      Scalar const goal_scale = std::max(
        config.grasped_boundary_pos_scale * config.grasped_boundary_pos_scale,
        config.grasped_boundary_rot_scale * config.grasped_boundary_rot_scale);
      lane.boundary_diag = Eigen::VectorXd::Zero(steps);
      lane.boundary_diag(0) = config.boundary_weight;
      lane.boundary_diag(steps - 1) = config.boundary_weight *
        (mode == planning_mode_e::free ? 1.0 : goal_scale);
      Eigen::MatrixXd A = Eigen::MatrixXd::Zero(steps, steps);
      for (int t = 0; t < steps; ++t) {
        Scalar diagonal = lane.boundary_diag(t);
        if (t > 0) {
          diagonal += smooth_weight(t - 1);
        }
        if (t < steps - 1) {
          diagonal += smooth_weight(t);
        }
        A(t, t) = diagonal;
      }
      for (int t = 0; t < steps - 1; ++t) {
        A(t, t + 1) = -smooth_weight(t);
        A(t + 1, t) = -smooth_weight(t);
      }
      lane.A_solver.compute(A);
      Eigen::MatrixXd A_swing = A;
      for (int t = 0; t < steps - 1; ++t) {
        Scalar const delta = (config.swing_smoothness_scale - 1.0) * smooth_weight(t);
        A_swing(t, t) += delta;
        A_swing(t + 1, t + 1) += delta;
        A_swing(t, t + 1) -= delta;
        A_swing(t + 1, t) -= delta;
      }
      lane.A_swing_solver.compute(A_swing);
      lane.path = std::move(path);
      lane.y = lane.path;
      lane.path_new.resize(static_cast<std::size_t>(steps));
      lane.alpha = config.step_size;
      lane.path_change = std::numeric_limits<Scalar>::infinity();
      lane.prev_violation = std::numeric_limits<Scalar>::infinity();
      lane.alm_enabled = config.collision_alm_enabled;
      lane.alm_state = {
        .beta = config.collision_alm_beta_init > 0.0 ? config.collision_alm_beta_init
                                                     : config.collision_weight,
        .duals = {},
      };
      return lane;
    }

    std::vector<Eigen::VectorXd> const& segment_lane_path(segment_lane_t const& lane) {
      switch (lane.phase) {
        case segment_lane_t::phase_e::point:
          return lane.y;
        case segment_lane_t::phase_e::trial:
          return lane.path_new;
        default:
          return lane.path;
      }
    }

    planner_detail::collision_alm_state_t const* segment_lane_alm(
      segment_lane_t const& lane) {
      return lane.alm_enabled && lane.phase != segment_lane_t::phase_e::final
        ? &lane.alm_state
        : nullptr;
    }

    void advance_segment_lane(
      segment_lane_t& lane, path_evaluation_t eval,
      motion_planning_config_t const& config, joint_bounds_t const& bounds) {
      switch (lane.phase) {
        case segment_lane_t::phase_e::round:
          // Restart FISTA for the changed augmented objective, retaining the
          // accepted path and line-search step as the legacy outer loop does.
          lane.y = lane.path;
          lane.momentum_prev = 1.0;
          lane.converged = false;
          lane.iter = 0;
          lane.path_eval = std::move(eval);
          lane.phase = segment_lane_t::phase_e::point;
          return;
        case segment_lane_t::phase_e::point: {
          lane.eval_y = std::move(eval);
          int const steps = lane.steps;
          int const dof = static_cast<int>(lane.y.front().size());
          Eigen::MatrixXd grad(steps, dof);
          for (int t = 0; t < steps; ++t) {
            grad.row(t) = lane.eval_y.grad.segment(t * dof, dof).transpose();
          }
          lane.natural_grad = lane.A_solver.solve(grad);
          if (dof > 0 && config.swing_smoothness_scale != 1.0) {
            lane.natural_grad.col(0) = lane.A_swing_solver.solve(grad.col(0));
          }
          lane.alpha *= bt_grow;
          lane.bt = 0;
          make_trial(lane, config, bounds);
          lane.phase = segment_lane_t::phase_e::trial;
          return;
        }
        case segment_lane_t::phase_e::trial: {
          Scalar const rhs =
            lane.eval_y.cost + lane.grad_dot_dx + lane.metric_norm_sq / (2.0 * lane.alpha);
          if (eval.cost <= rhs + 1e-9) {
            accept(lane, std::move(eval), config, bounds);
            return;
          }
          lane.alpha *= bt_shrink;
          if (++lane.bt == bt_max) {
            accept(lane, std::move(eval), config, bounds);
            return;
          }
          make_trial(lane, config, bounds);
          return;
        }
        case segment_lane_t::phase_e::final:
          lane.path_eval = std::move(eval);
          lane.phase = segment_lane_t::phase_e::done;
          return;
        case segment_lane_t::phase_e::done:
          return;
      }
    }

  }  // namespace motion_detail

  motion_result_t solve_free_motion(
    free_motion_problem_t const& problem, motion_planning_config_t const& config,
    motion_profile_t* profile) {
    detail::ProfileTimer const timer {profile == nullptr ? nullptr : &profile->seconds};
    return solve_motion(
      problem.scene, problem.robot, problem.waypoints, config, std::nullopt, profile);
  }

  motion_result_t solve_grasped_motion(
    grasped_motion_problem_t const& problem, motion_planning_config_t const& config,
    motion_profile_t* profile) {
    detail::ProfileTimer const timer {profile == nullptr ? nullptr : &profile->seconds};
    return solve_motion(
      problem.scene, problem.robot, problem.waypoints, config, problem.attachment,
      profile);
  }

  std::vector<motion_result_t> solve_motion_batch(
    std::vector<motion_request_t> const& requests, int worker_count) {
    std::vector<motion_result_t> results(requests.size());
    detail::planner_parallel_for(requests.size(), worker_count, [&](std::size_t i) {
      results[i] = std::visit(
        [&](auto const& problem) {
          if constexpr (std::is_same_v<std::decay_t<decltype(problem)>, free_motion_problem_t>) {
            return solve_free_motion(problem, requests[i].config);
          } else {
            return solve_grasped_motion(problem, requests[i].config);
          }
        },
        requests[i].problem);
    });
    return results;
  }

}  // namespace stacking_core
