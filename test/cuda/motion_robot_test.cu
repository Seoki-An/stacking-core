#include "../../src/cuda/packing.hpp"
#include "../../src/planner/cuda/robot.cuh"
#include "../../src/planner/grasp/evaluation.hpp"

#include <stacking_core/io/urdf.hpp>

#include <cmath>
#include <cstdio>
#include <random>
#include <source_location>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace stacking_core;
using cuda_detail::robot_chain_t;
using cuda_detail::robot_jacobian_t;
using cuda_detail::robot_max_links;

void require(bool condition,
             std::source_location location = std::source_location::current()) {
  if (!condition)
    throw std::runtime_error("motion robot test requirement failed at line " +
                             std::to_string(location.line()));
}

void check(cudaError_t error) {
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}

struct sample_t {
  float q[cuda_detail::robot_max_dof];
  cuda_pose_t link_from_body;
};

struct output_t {
  cuda_pose_t poses[robot_max_links];
  robot_jacobian_t jacobians[robot_max_links];
};

__global__ void robot_kernel(robot_chain_t const* chain, sample_t const* samples, int count,
                             output_t* outputs) {
  int const index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count)
    return;
  output_t& out = outputs[index];
  cuda_detail::vec_t axes[robot_max_links];
  cuda_detail::robot_poses(*chain, samples[index].q, out.poses, axes);
  for (int link = 0; link < chain->link_count; ++link)
    out.jacobians[link] = cuda_detail::robot_body_jacobian(
        cuda_detail::robot_link_jacobian(*chain, out.poses, axes, link), out.poses[link],
        samples[index].link_from_body);
}

pose_t rotated(Vector3 position, Scalar angle, Vector3 axis) {
  return pose_t{position, Quaternion{Eigen::AngleAxis<Scalar>{angle, axis.normalized()}}};
}

// Revolute, prismatic, fixed and mimic joints below an offset root.
KinematicState synthetic_state() {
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
      joint(1, joint_type_e::revolute, 1, 2, rotated({0.0, 0.1, 0.3}, 0.4, {1, 2, 0}), {0, 0, 1}),
      joint(2, joint_type_e::prismatic, 2, 3, rotated({0.2, 0.0, 0.05}, -0.3, {0, 1, 1}),
            {1, 0.2, 0}),
      joint(3, joint_type_e::fixed, 3, 4, rotated({0.0, 0.12, 0.0}, 0.2, {1, 0, 0}), {1, 0, 0}),
      joint(4, joint_type_e::revolute, 4, 5, rotated({0.1, 0.0, 0.2}, 0.1, {1, 0, 0}),
            {0.3, -1, 0}),
      joint(5, joint_type_e::revolute, 2, 6, rotated({-0.1, 0.05, 0.0}, 0.3, {0, 0, 1}),
            {1, 1, 0}),
  };
  joints[4].mimic = joint_mimic_t{.source = JointId{4}, .multiplier = -0.5, .offset = 0.1};
  std::vector<kinematic_link_t> links;
  for (std::uint64_t id = 1; id <= 6; ++id)
    links.push_back({.id = LinkId{id}, .name = "link" + std::to_string(id)});
  KinematicState state{FrameId{1}, std::make_shared<KinematicModel>(kinematic_model_config_t{
                                       .links = std::move(links), .joints = std::move(joints)})};
  state.setFrameFromRoot(LinkId{1}, rotated({0.5, -0.2, 0.1}, 0.7, {0.3, 1, -0.2}));
  return state;
}

void compare(KinematicState state, std::mt19937& random) {
  std::vector<std::uint64_t> link_ids;
  robot_chain_t const chain = cuda_detail::pack_robot_chain(state, link_ids);
  std::uniform_real_distribution<Scalar> unit(-1.0, 1.0);
  int const count = 64;
  std::vector<sample_t> samples(count);
  std::vector<Eigen::VectorXd> positions;
  std::vector<pose_t> offsets;
  for (int i = 0; i < count; ++i) {
    Eigen::VectorXd q(chain.dof);
    for (int d = 0; d < chain.dof; ++d) {
      q(d) = 2.0 * unit(random);
      samples[i].q[d] = static_cast<float>(q(d));
    }
    pose_t const offset = rotated({0.1 * unit(random), 0.1 * unit(random), 0.1 * unit(random)},
                                  unit(random), {unit(random), unit(random), 1.0});
    samples[i].link_from_body = cuda_detail::pack_pose(offset);
    positions.push_back(q);
    offsets.push_back(offset);
  }
  robot_chain_t* device_chain = nullptr;
  sample_t* device_samples = nullptr;
  output_t* device_outputs = nullptr;
  check(cudaMalloc(&device_chain, sizeof(robot_chain_t)));
  check(cudaMalloc(&device_samples, count * sizeof(sample_t)));
  check(cudaMalloc(&device_outputs, count * sizeof(output_t)));
  check(cudaMemcpy(device_chain, &chain, sizeof(robot_chain_t), cudaMemcpyHostToDevice));
  check(cudaMemcpy(device_samples, samples.data(), count * sizeof(sample_t),
                   cudaMemcpyHostToDevice));
  robot_kernel<<<(count + 31) / 32, 32>>>(device_chain, device_samples, count, device_outputs);
  check(cudaGetLastError());
  std::vector<output_t> outputs(count);
  check(cudaMemcpy(outputs.data(), device_outputs, count * sizeof(output_t),
                   cudaMemcpyDeviceToHost));
  cudaFree(device_chain);
  cudaFree(device_samples);
  cudaFree(device_outputs);

  for (int i = 0; i < count; ++i) {
    state.setPositions(positions[i]);
    KinematicSnapshot const snapshot = forward_kinematics(state);
    for (int l = 0; l < chain.link_count; ++l) {
      LinkId const link{link_ids[l]};
      pose_t const& pose = snapshot.frameFromLink(link);
      cuda_pose_t const& actual = outputs[i].poses[l];
      for (int k = 0; k < 3; ++k)
        require(std::abs(actual.value[k] - pose.position[k]) < 5e-6);
      Quaternion const q{actual.value[6], actual.value[3], actual.value[4], actual.value[5]};
      require(q.angularDistance(pose.orientation) < 1e-5);
      Matrix6X const expected = grasp_detail::body_pose_jacobian(snapshot, link, offsets[i]);
      for (int r = 0; r < 6; ++r)
        for (int c = 0; c < chain.dof; ++c)
          require(std::abs(outputs[i].jacobians[l].v[cuda_detail::robot_max_dof * r + c] - expected(r, c)) <
                  1e-5 * (1.0 + std::abs(expected(r, c))));
    }
  }
}

} // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::puts("no CUDA device; skipping motion robot test");
    return 77;
  }
  std::mt19937 random{17};
  UrdfModel const excavator = load_urdf_model(EXCAVATOR_URDF);
  compare(KinematicState{FrameId{1}, excavator.kinematicsPtr()}, random);
  compare(synthetic_state(), random);
  std::puts("robot kinematics match the CPU");
}
