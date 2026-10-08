#include "../../src/cuda/packing.hpp"
#include "../../src/planner/cuda/hand.cuh"
#include "../../src/planner/grasp/evaluation.hpp"

#include <stacking_core/io/urdf.hpp>

#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <source_location>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace stacking_core;
using cuda_detail::grasp_hand_body_t;
using cuda_detail::grasp_hand_t;

void require(bool condition,
             std::source_location location = std::source_location::current()) {
  if (!condition)
    throw std::runtime_error("grasp hand test requirement failed at line " +
                             std::to_string(location.line()));
}

void check(cudaError_t error) {
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}

struct hand_case_t {
  cuda_pose_t frame_from_grasp;
  float opening;
  bool include_opening;
};

__global__ void hand_kernel(grasp_hand_t const* hand, hand_case_t const* cases, int count,
                            grasp_hand_body_t* bodies) {
  int const index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count)
    return;
  cuda_detail::hand_kinematics(*hand, cases[index].frame_from_grasp, cases[index].opening,
                               cases[index].include_opening,
                               bodies + index * cuda_detail::grasp_hand_max_bodies);
}

std::shared_ptr<BodyModel const> cube(std::uint64_t id) {
  Matrix3X nodes(3, 8);
  nodes << -1, -1, -1, -1, 1, 1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, -1, 1,
      -1, 1;
  std::vector<geometry_config_t> geometries;
  geometries.emplace_back(dsf_vert_geometry_config_t{
      .properties = {.id = GeometryId{1}, .body_from_geometry = {}, .material = {}},
      .nodes = 0.02 * nodes,
      .sharpness = 20,
  });
  return std::make_shared<BodyModel>(body_model_config_t{
      .id = BodyModelId{id}, .inertial = std::nullopt, .geometries = std::move(geometries)});
}

pose_t rotated(Vector3 position, Scalar angle, Vector3 axis) {
  return pose_t{position, Quaternion{Eigen::AngleAxis<Scalar>{angle, axis.normalized()}}};
}

// Fixed, revolute, and mimic joints with offsets and a rotated grasp frame.
gripper_model_t synthetic_gripper() {
  auto joint = [](std::uint64_t id, joint_type_e type, std::uint64_t parent,
                  std::uint64_t child, pose_t zero, Vector3 axis) {
    return kinematic_joint_t{.id = JointId{id},
                             .name = "joint" + std::to_string(id),
                             .type = type,
                             .parent = LinkId{parent},
                             .child = LinkId{child},
                             .parent_from_child_zero = zero,
                             .axis = axis.normalized(),
                             .limit = type == joint_type_e::fixed
                                          ? std::nullopt
                                          : std::optional{joint_limit_t{-3.0, 3.0}},
                             .mimic = std::nullopt};
  };
  std::vector<kinematic_joint_t> joints{
      joint(1, joint_type_e::fixed, 1, 2, rotated({0.0, 0.05, 0.3}, 0.4, {1, 2, 0}), {1, 0, 0}),
      joint(2, joint_type_e::revolute, 2, 3, rotated({0.1, 0.0, 0.05}, -0.3, {0, 1, 1}),
            {0, 1, 0.2}),
      joint(3, joint_type_e::revolute, 3, 4, rotated({0.0, 0.12, 0.0}, 0.2, {1, 0, 0}),
            {0, 0, 1}),
      joint(4, joint_type_e::revolute, 2, 5, rotated({-0.1, 0.0, 0.05}, 0.1, {1, 0, 0}),
            {0.3, -1, 0}),
  };
  joints[2].mimic = joint_mimic_t{.source = JointId{2}, .multiplier = -0.5, .offset = 0.1};
  std::vector<kinematic_link_t> links;
  for (std::uint64_t id = 1; id <= 5; ++id)
    links.push_back({.id = LinkId{id}, .name = "link" + std::to_string(id)});
  auto model = std::make_shared<KinematicModel>(
      kinematic_model_config_t{.links = std::move(links), .joints = std::move(joints)});
  Eigen::VectorXd offset(2), direction(2);
  offset << 0.1, -0.2;
  direction << 0.8, -1.3;
  return gripper_model_t{
      .state = KinematicState{FrameId{1}, model},
      .root_link = LinkId{1},
      .grasp_from_root = rotated({0.02, -0.01, 0.15}, 0.7, {0.3, 1, -0.2}),
      .opening_offset = offset,
      .opening_direction = direction,
      .opening_lower = -0.2,
      .opening_upper = 0.4,
      .collision_bodies = {{LinkId{4}, EntityId{201}, cube(11)},
                           {LinkId{5}, EntityId{202}, cube(12)},
                           {LinkId{2}, EntityId{203}, cube(13)}},
      .contact_geometries = {},
  };
}

gripper_model_t reference_gripper() {
  UrdfModel model = load_urdf_model(GRASP_REFERENCE_URDF);
  LinkId const root = model.kinematics().findLink("root")->id;
  LinkId const left = model.kinematics().findLink("left_pad")->id;
  LinkId const right = model.kinematics().findLink("right_pad")->id;
  return gripper_model_t{
      .state = KinematicState{FrameId{1}, model.kinematicsPtr()},
      .root_link = root,
      .grasp_from_root = {},
      .opening_offset = Eigen::VectorXd::Zero(2),
      .opening_direction = Eigen::VectorXd::Ones(2),
      .opening_lower = -0.1,
      .opening_upper = 0.1,
      .collision_bodies = {{left, EntityId{201}, model.bodyModelPtr(left)},
                           {right, EntityId{202}, model.bodyModelPtr(right)}},
      .contact_geometries = {},
  };
}

void compare(gripper_model_t const& gripper, std::mt19937& random) {
  grasp_hand_t const hand = cuda_detail::pack_grasp_hand(gripper);
  std::uniform_real_distribution<Scalar> unit(-1.0, 1.0);
  std::vector<grasp_t> grasps;
  std::vector<hand_case_t> cases;
  for (int i = 0; i < 64; ++i) {
    grasp_t const grasp{
        .frame_from_grasp = rotated({0.5 * unit(random), 0.5 * unit(random), unit(random)},
                                    3.0 * unit(random),
                                    {unit(random), unit(random), unit(random) + 1.5}),
        .opening = 0.5 * (gripper.opening_lower + gripper.opening_upper) +
                   0.5 * (gripper.opening_upper - gripper.opening_lower) * unit(random),
    };
    for (bool include_opening : {true, false}) {
      grasps.push_back(grasp);
      cases.push_back({cuda_detail::pack_pose(grasp.frame_from_grasp),
                       static_cast<float>(include_opening ? grasp.opening
                                                          : gripper.opening_upper),
                       include_opening});
    }
  }

  grasp_hand_t* device_hand = nullptr;
  hand_case_t* device_cases = nullptr;
  grasp_hand_body_t* device_bodies = nullptr;
  std::size_t const body_slots = cases.size() * cuda_detail::grasp_hand_max_bodies;
  check(cudaMalloc(&device_hand, sizeof(grasp_hand_t)));
  check(cudaMalloc(&device_cases, cases.size() * sizeof(hand_case_t)));
  check(cudaMalloc(&device_bodies, body_slots * sizeof(grasp_hand_body_t)));
  check(cudaMemcpy(device_hand, &hand, sizeof(grasp_hand_t), cudaMemcpyHostToDevice));
  check(cudaMemcpy(device_cases, cases.data(), cases.size() * sizeof(hand_case_t),
                   cudaMemcpyHostToDevice));
  hand_kernel<<<(static_cast<int>(cases.size()) + 63) / 64, 64>>>(
      device_hand, device_cases, static_cast<int>(cases.size()), device_bodies);
  check(cudaGetLastError());
  std::vector<grasp_hand_body_t> bodies(body_slots);
  check(cudaMemcpy(bodies.data(), device_bodies, body_slots * sizeof(grasp_hand_body_t),
                   cudaMemcpyDeviceToHost));
  cudaFree(device_hand);
  cudaFree(device_cases);
  cudaFree(device_bodies);

  for (std::size_t c = 0; c < cases.size(); ++c) {
    std::vector<grasp_detail::hand_body_t> const expected =
        grasp_detail::instantiate_hand(gripper, grasps[c], cases[c].include_opening);
    require(static_cast<int>(expected.size()) == hand.body_count);
    for (std::size_t b = 0; b < expected.size(); ++b) {
      grasp_hand_body_t const& actual = bodies[c * cuda_detail::grasp_hand_max_bodies + b];
      pose_t const& pose = expected[b].body.frameFromBody();
      Quaternion const q{actual.frame_from_body.value[6], actual.frame_from_body.value[3],
                         actual.frame_from_body.value[4], actual.frame_from_body.value[5]};
      for (int k = 0; k < 3; ++k)
        require(std::abs(actual.frame_from_body.value[k] - pose.position[k]) < 2e-6);
      require(q.angularDistance(pose.orientation) < 1e-5);
      for (int r = 0; r < 6; ++r)
        for (int col = 0; col < 7; ++col) {
          Scalar const value = expected[b].jac(r, col);
          require(std::abs(actual.jac.v[7 * r + col] - value) < 5e-6 * (1.0 + std::abs(value)));
        }
      require(actual.moves_with_opening == expected[b].moves_with_opening);
    }
  }
}

} // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::puts("no CUDA device; skipping grasp hand test");
    return 77;
  }
  std::mt19937 random{11};
  compare(reference_gripper(), random);
  compare(synthetic_gripper(), random);

  // The grasp moves the root link, so it must not have a parent joint.
  gripper_model_t moved_root = synthetic_gripper();
  moved_root.root_link = LinkId{3};
  bool rejected = false;
  try {
    static_cast<void>(cuda_detail::pack_grasp_hand(moved_root));
  } catch (std::invalid_argument const&) {
    rejected = true;
  }
  require(rejected);
  std::puts("grasp hand kinematics match the CPU");
}
