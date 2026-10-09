#pragma once
// A two-phase grasp problem for the CUDA grasp tests: a parallel gripper with
// pads, ordered teeth and role-less geometries, a compound target, planes and
// an obstacle.

#include <stacking_core/geometry/plane.hpp>
#include <stacking_core/planner/grasp.hpp>

#include <memory>
#include <string>
#include <vector>

namespace grasp_fixture {
using namespace stacking_core;

inline pose_t rotated(Vector3 position, Scalar angle, Vector3 axis) {
  return pose_t{position, Quaternion{Eigen::AngleAxis<Scalar>{angle, axis.normalized()}}};
}

inline geometry_config_t cube(std::uint64_t id, Scalar half, pose_t body_from_geometry) {
  Matrix3X nodes(3, 8);
  nodes << -1, -1, -1, -1, 1, 1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, -1, 1,
      -1, 1;
  return dsf_vert_geometry_config_t{
      .properties = {.id = GeometryId{id}, .body_from_geometry = body_from_geometry,
                     .material = {}},
      .nodes = half * nodes,
      .sharpness = 20,
  };
}

inline std::shared_ptr<BodyModel const> model(std::uint64_t id, std::vector<geometry_config_t> geometries) {
  return std::make_shared<BodyModel>(body_model_config_t{
      .id = BodyModelId{id}, .inertial = std::nullopt, .geometries = std::move(geometries)});
}

// A parallel gripper whose fingers hold a pad and two teeth each, with a
// role-less finger geometry and palm.
inline gripper_model_t gripper() {
  auto finger = [](std::uint64_t id, Scalar x, Vector3 axis) {
    return kinematic_joint_t{.id = JointId{id},
                             .name = "finger" + std::to_string(id),
                             .type = joint_type_e::prismatic,
                             .parent = LinkId{1},
                             .child = LinkId{id + 1},
                             .parent_from_child_zero = rotated({x, 0.0, 0.0}, 0.05, {0, 0, 1}),
                             .axis = axis,
                             .limit = joint_limit_t{-0.1, 0.1},
                             .mimic = std::nullopt};
  };
  auto kinematics = std::make_shared<KinematicModel>(kinematic_model_config_t{
      .links = {{.id = LinkId{1}, .name = "root"},
                {.id = LinkId{2}, .name = "left"},
                {.id = LinkId{3}, .name = "right"}},
      .joints = {finger(1, 0.06, Vector3::UnitX()), finger(2, -0.06, -Vector3::UnitX())},
  });
  auto finger_geometries = [] {
    std::vector<geometry_config_t> out;
    out.push_back(cube(1, 0.02, {}));
    out.push_back(cube(2, 0.008, rotated({0.0, 0.0, -0.035}, 0.2, {1, 0, 0})));
    out.push_back(cube(3, 0.008, rotated({0.0, 0.0, 0.035}, -0.1, {0, 1, 0})));
    return out;
  };
  std::vector<geometry_config_t> right = finger_geometries();
  right.push_back(cube(4, 0.006, rotated({0.0, 0.04, 0.0}, 0.0, {0, 0, 1})));
  std::vector<geometry_config_t> palm;
  palm.push_back(cube(1, 0.02, rotated({0.0, 0.0, 0.09}, 0.0, {0, 0, 1})));
  Eigen::VectorXd direction(2);
  direction << 0.5, 0.5;
  using role_t = grasp_contact_geometry_t;
  auto const left_side = grasp_contact_side_e::left, right_side = grasp_contact_side_e::right;
  auto const tooth = grasp_contact_type_e::tooth;
  return gripper_model_t{
      .state = KinematicState{FrameId{1}, kinematics},
      .root_link = LinkId{1},
      .grasp_from_root = rotated({0.0, 0.0, 0.01}, 0.1, {0, 1, 0}),
      .opening_offset = Eigen::VectorXd::Zero(2),
      .opening_direction = direction,
      .opening_lower = -0.03,
      .opening_upper = 0.03,
      .collision_bodies = {{LinkId{2}, EntityId{101}, model(11, finger_geometries())},
                           {LinkId{3}, EntityId{102}, model(12, std::move(right))},
                           {LinkId{1}, EntityId{103}, model(13, std::move(palm))}},
      .contact_geometries =
          {role_t{EntityId{101}, GeometryId{1}, left_side},
           role_t{EntityId{101}, GeometryId{3}, left_side, tooth, 1},
           role_t{EntityId{101}, GeometryId{2}, left_side, tooth, 0, true, false},
           role_t{EntityId{102}, GeometryId{2}, right_side, tooth, 1},
           role_t{EntityId{102}, GeometryId{3}, right_side, tooth, 0, false, true},
           role_t{EntityId{102}, GeometryId{1}, right_side}},
  };
}

// A compound target with a support plane and a far obstacle; the place phase
// moves the target and tilts its plane.
inline grasp_problem_t problem() {
  std::vector<geometry_config_t> target_geometries;
  target_geometries.push_back(cube(1, 0.04, {}));
  target_geometries.push_back(cube(2, 0.025, rotated({0.0, 0.01, 0.05}, 0.3, {0, 0, 1})));
  auto const target = model(1, std::move(target_geometries));
  std::vector<geometry_config_t> plane_geometries;
  plane_geometries.emplace_back(plane_geometry_config_t{
      .properties = {.id = GeometryId{1}, .body_from_geometry = {}, .material = {}}});
  auto const plane = model(2, std::move(plane_geometries));
  std::vector<geometry_config_t> obstacle_geometries;
  obstacle_geometries.push_back(cube(1, 0.05, {}));
  auto const obstacle = model(3, std::move(obstacle_geometries));

  auto phase = [&](pose_t target_pose, pose_t plane_pose) {
    std::vector<BodyInstance> bodies;
    auto add = [&](std::uint64_t id, std::shared_ptr<BodyModel const> body, pose_t pose) {
      bodies.emplace_back(body_instance_config_t{.id = EntityId{id},
                                                 .model = std::move(body),
                                                 .frame_from_body = pose,
                                                 .motion = {},
                                                 .mobility = mobility_e::static_body});
    };
    add(1, target, target_pose);
    add(2, plane, plane_pose);
    add(3, obstacle, rotated({0.4, 0.3, 0.0}, 0.0, {0, 0, 1}));
    auto snapshot = std::make_shared<SceneSnapshot>(
        scene_snapshot_config_t{.frame = FrameId{1}, .bodies = std::move(bodies)});
    return phase_scene_t{
        SceneView{snapshot, {EntityId{1}, EntityId{2}, EntityId{3}}}, EntityId{1}};
  };
  return grasp_problem_t{
      .phases = {phase(rotated({0.0, 0.0, 0.0}, 0.1, {0, 0, 1}),
                       rotated({0.0, 0.0, -0.045}, 0.0, {1, 0, 0})),
                 phase(rotated({0.5, 0.2, 0.1}, 0.7, {0.2, 0.1, 1}),
                       rotated({0.5, 0.2, 0.05}, 0.15, {1, 0.3, 0}))},
      .gripper = gripper(),
      .seed = {},
  };
}

} // namespace grasp_fixture
