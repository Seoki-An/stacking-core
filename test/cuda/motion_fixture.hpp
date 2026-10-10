#pragma once
// A motion problem for the CUDA motion tests: the excavator chain carrying
// cube collision bodies on three links with one self pair, near a plane and
// single and compound cube obstacles, with a target that the grasped case
// carries. A wide collision margin makes many pairs contribute.

#include <stacking_core/io/urdf.hpp>
#include <stacking_core/planner/motion.hpp>

#include <memory>
#include <optional>
#include <vector>

namespace motion_fixture {
using namespace stacking_core;

inline std::shared_ptr<BodyModel const> cube(std::uint64_t id, std::vector<Vector3> centers,
                                      Scalar half) {
  Matrix3X nodes(3, 8);
  nodes << -1, -1, -1, -1, 1, 1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, -1, 1,
      -1, 1;
  std::vector<geometry_config_t> geometries;
  for (std::size_t g = 0; g < centers.size(); ++g)
    geometries.emplace_back(dsf_vert_geometry_config_t{
        .properties = {.id = GeometryId{g + 1},
                       .body_from_geometry = pose_t{centers[g], Quaternion::Identity()},
                       .material = {}},
        .nodes = half * nodes,
        .sharpness = 20,
    });
  return std::make_shared<BodyModel>(body_model_config_t{
      .id = BodyModelId{id}, .inertial = std::nullopt, .geometries = std::move(geometries)});
}

inline std::shared_ptr<BodyModel const> plane_model() {
  std::vector<geometry_config_t> geometries;
  geometries.emplace_back(plane_geometry_config_t{
      .properties = {.id = GeometryId{1}, .body_from_geometry = {}, .material = {}}});
  return std::make_shared<BodyModel>(body_model_config_t{
      .id = BodyModelId{90}, .inertial = std::nullopt, .geometries = std::move(geometries)});
}

inline pose_t at(Vector3 position) {
  return pose_t{position, Quaternion{Eigen::AngleAxis<Scalar>{0.3, Vector3{0.2, 1, 0.4}.normalized()}}};
}

struct problem_t {
  SceneView scene;
  motion_robot_t robot;
  std::optional<attachment_t> attachment;
  motion_planning_config_t config;
  Eigen::VectorXd q0, q1;
  LinkId tool;
};

// spread moves the two cube obstacles that much farther from the arm.
inline problem_t make_problem(char const* urdf_path, bool grasped, Scalar spread = 0.0) {
  UrdfModel const urdf = load_urdf_model(urdf_path);
  KinematicModel const& model = urdf.kinematics();
  LinkId const boom = model.findLink("cs_boom")->id, arm = model.findLink("cs_arm")->id,
               tool = model.findLink("cs_rotate")->id;
  Eigen::VectorXd q0(6), q1(6);
  q0 << 0.1, 0.2, -0.2, -0.1, 0.1, 0.0;
  q1 << 0.6, 0.0, 0.1, 0.1, 0.0, 0.4;
  KinematicState state{FrameId{1}, urdf.kinematicsPtr()};
  state.setPositions(q0);
  KinematicSnapshot const home = forward_kinematics(state);

  // Obstacles near the links along the path, a compound one, a plane and a
  // target that is carried in the grasped case.
  auto const link_cube = cube(1, {Vector3::Zero()}, 0.4);
  std::vector<BodyInstance> bodies;
  auto add = [&](std::uint64_t id, std::shared_ptr<BodyModel const> body, pose_t pose) {
    bodies.emplace_back(body_instance_config_t{.id = EntityId{id},
                                               .model = std::move(body),
                                               .frame_from_body = pose,
                                               .motion = {},
                                               .mobility = mobility_e::static_body});
  };
  add(1, plane_model(), pose_t{Vector3{0, 0, -0.5}, Quaternion::Identity()});
  add(10, cube(2, {Vector3::Zero()}, 0.5),
      at(home.frameFromLink(boom).position + Vector3{0.9 + spread, 0.6 + spread, 0.0}));
  add(11, cube(3, {Vector3::Zero(), Vector3{0.0, 0.0, 0.7}}, 0.35),
      at(home.frameFromLink(arm).position + Vector3{0.2, -1.1 - spread, 0.3}));
  pose_t const target_pose = home.frameFromLink(tool);
  add(20, cube(4, {Vector3::Zero()}, 0.3), target_pose);
  auto snapshot = std::make_shared<SceneSnapshot>(
      scene_snapshot_config_t{.frame = FrameId{1}, .bodies = std::move(bodies)});
  SceneView const scene{snapshot, {EntityId{1}, EntityId{10}, EntityId{11}, EntityId{20}}};

  motion_robot_t robot{
      .initial_state = state,
      .tool_link = tool,
      .link_from_tool = pose_t{Vector3{0.1, 0.0, -0.2}, Quaternion::Identity()},
      .gripper_opening = 0.0,
      .ik_initializer = {},
      .collision_bodies = {{boom, EntityId{2001}, link_cube},
                           {arm, EntityId{2002}, link_cube},
                           {tool, EntityId{2003}, link_cube}},
      .self_collision_pairs = {{EntityId{2001}, EntityId{2003}}},
  };
  std::optional<attachment_t> attachment;
  if (grasped)
    attachment = attachment_t{.body = EntityId{20}, .link = tool,
                              .link_from_body = compose(inverse(home.frameFromLink(tool)),
                                                        target_pose)};
  motion_planning_config_t config;
  config.collision_margin = 1.0;
  config.collision_penetration_clamp = grasped ? 0.3 : 0.0;
  config.swing_smoothness_scale = 0.25;
  config.collision_alm_enabled = grasped;
  return problem_t{scene, robot, attachment, config, q0, q1, tool};
}

} // namespace motion_fixture
