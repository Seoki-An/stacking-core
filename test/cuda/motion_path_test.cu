#include "../../src/cuda/packing.hpp"
#include "../../src/planner/cuda/motion_path.cuh"
#include "../../src/planner/motion_detail.hpp"

#include <stacking_core/collision.hpp>
#include <stacking_core/io/urdf.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <source_location>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace stacking_core;
using cuda_detail::motion_collision_t;
using cuda_detail::motion_key_t;
using cuda_detail::motion_layout_t;
using cuda_detail::motion_pair_t;
using cuda_detail::motion_sample_t;

constexpr int steps = 12;
constexpr int count = 6;

void require(bool condition,
             std::source_location location = std::source_location::current()) {
  if (!condition)
    throw std::runtime_error("motion path test requirement failed at line " +
                             std::to_string(location.line()));
}

void check(cudaError_t error) {
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}

template <typename T> T* upload(std::vector<T> const& values) {
  T* out = nullptr;
  check(cudaMalloc(&out, std::max<std::size_t>(1, values.size()) * sizeof(T)));
  if (!values.empty())
    check(cudaMemcpy(out, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
  return out;
}

template <typename T> std::vector<T> download(T const* values, std::size_t size) {
  std::vector<T> out(size);
  check(cudaMemcpy(out.data(), values, size * sizeof(T), cudaMemcpyDeviceToHost));
  return out;
}

struct all_evaluated_t {
  __device__ bool operator()(int) const {
    return true;
  }
};

struct segment_t {
  float path[steps * cuda_detail::robot_max_dof];
  float q_init[cuda_detail::robot_max_dof], q_goal[cuda_detail::robot_max_dof];
  cuda_pose_t tool_goal;
};

__global__ void kinematics_kernel(motion_layout_t const* layout, segment_t const* segments,
                                  motion_sample_t* samples) {
  int const index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count * steps)
    return;
  int const t = index % steps;
  cuda_detail::motion_sample_kinematics(
      *layout, segments[index / steps].path + t * layout->chain.dof, samples[index]);
}

__global__ void collision_kernel(motion_layout_t const* layout, motion_pair_t const* pairs,
                                 motion_key_t const* keys, int pair_count, int key_count,
                                 motion_sample_t const* samples,
                                 cuda_query_result_t const* results, float const* duals,
                                 float beta, float* violations, motion_collision_t* out) {
  int const index = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (index >= count * steps)
    return;
  int const t = index % steps;
  motion_collision_t const terms = cuda_detail::motion_collision_terms(
      *layout, pairs, keys, pair_count, key_count, t, steps, samples[index],
      results + static_cast<long>(index) * pair_count, all_evaluated_t{},
      duals == nullptr ? nullptr : duals + static_cast<long>(t) * key_count, beta,
      violations + static_cast<long>(index) * key_count);
  if ((threadIdx.x & 31) == 0)
    out[index] = terms;
}

__global__ void path_kernel(motion_layout_t const* layout, segment_t const* segments,
                            motion_collision_t const* collision, float* costs, float* grads) {
  int const c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= count)
    return;
  int const dof = layout->chain.dof;
  segment_t const& segment = segments[c];
  float* grad = grads + c * steps * dof;
  float cost = cuda_detail::motion_path_terms(*layout, steps, segment.path, segment.q_init,
                                              segment.q_goal, segment.tool_goal, grad);
  for (int t = 0; t < steps; ++t) {
    motion_collision_t const& terms = collision[c * steps + t];
    cost += terms.cost;
    for (int d = 0; d < dof; ++d)
      grad[t * dof + d] += terms.grad.v[d];
  }
  costs[c] = cost;
}

std::shared_ptr<BodyModel const> cube(std::uint64_t id, std::vector<Vector3> centers,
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

std::shared_ptr<BodyModel const> plane_model() {
  std::vector<geometry_config_t> geometries;
  geometries.emplace_back(plane_geometry_config_t{
      .properties = {.id = GeometryId{1}, .body_from_geometry = {}, .material = {}}});
  return std::make_shared<BodyModel>(body_model_config_t{
      .id = BodyModelId{90}, .inertial = std::nullopt, .geometries = std::move(geometries)});
}

pose_t at(Vector3 position) {
  return pose_t{position, Quaternion{Eigen::AngleAxis<Scalar>{0.3, Vector3{0.2, 1, 0.4}.normalized()}}};
}

void run(bool grasped, std::mt19937& random) {
  UrdfModel const urdf = load_urdf_model(EXCAVATOR_URDF);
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
      at(home.frameFromLink(boom).position + Vector3{0.9, 0.6, 0.0}));
  add(11, cube(3, {Vector3::Zero(), Vector3{0.0, 0.0, 0.7}}, 0.35),
      at(home.frameFromLink(arm).position + Vector3{0.2, -1.1, 0.3}));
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

  cuda_detail::motion_problem_tables_t const tables =
      cuda_detail::pack_motion_problem(scene, robot, attachment, config);
  int const pair_count = static_cast<int>(tables.pairs.size());
  int const key_count = static_cast<int>(tables.keys.size());
  int const dof = tables.layout.chain.dof;

  // Paths, multipliers and the CPU features of every pair at every sample.
  std::uniform_real_distribution<Scalar> unit(-1.0, 1.0);
  planner_detail::collision_alm_state_t alm{.beta = 50.0, .duals = {}};
  std::vector<float> duals(steps * key_count, 0.f);
  for (int t = 0; t < steps; ++t)
    for (int k = 0; k < key_count; k += 3) {
      motion_key_t const& key = tables.keys[k];
      Scalar const lambda = 0.2 + 0.1 * t;
      alm.duals[{t, EntityId{std::min(key.first, key.second)},
                 EntityId{std::max(key.first, key.second)}}] = lambda;
      duals[t * key_count + k] = static_cast<float>(lambda);
    }
  std::vector<segment_t> segments(count);
  std::vector<std::vector<Eigen::VectorXd>> paths(count);
  std::vector<cuda_query_result_t> results(static_cast<std::size_t>(count) * steps * pair_count);
  for (int c = 0; c < count; ++c) {
    for (int t = 0; t < steps; ++t) {
      Eigen::VectorXd q = q0 + (q1 - q0) * (t / (steps - 1.0));
      for (int d = 0; d < dof; ++d)
        q(d) += 0.05 * unit(random);
      paths[c].push_back(q);
      for (int d = 0; d < dof; ++d)
        segments[c].path[t * dof + d] = static_cast<float>(q(d));
      state.setPositions(q);
      KinematicSnapshot const snapshot_t = forward_kinematics(state);
      std::vector<BodyInstance> moving;
      for (motion_link_body_t const& binding : robot.collision_bodies)
        moving.emplace_back(body_instance_config_t{
            .id = binding.entity, .model = binding.body_model,
            .frame_from_body = snapshot_t.frameFromLink(binding.link), .motion = {},
            .mobility = mobility_e::kinematic});
      if (attachment)
        moving.emplace_back(body_instance_config_t{
            .id = attachment->body, .model = scene.body(attachment->body).modelPtr(),
            .frame_from_body = compose(snapshot_t.frameFromLink(attachment->link),
                                       attachment->link_from_body),
            .motion = {}, .mobility = mobility_e::kinematic});
      for (int p = 0; p < pair_count; ++p) {
        motion_pair_t const& pair = tables.pairs[p];
        BodyInstance const& first = moving[pair.first_moving];
        BodyInstance const& second = pair.second_moving >= 0
                                         ? moving[pair.second_moving]
                                         : scene.body(EntityId{tables.keys[pair.key].second});
        diffable_contact_feature_t const feature = compute_diffable_contact(
            first, first.model().geometry(pair.first_geometry).id(), second,
            second.model().geometry(pair.second_geometry).id());
        cuda_query_result_t& result = results[(c * steps + t) * pair_count + p];
        result.gap = static_cast<float>(feature.gap);
        for (int k = 0; k < 12; ++k)
          result.d_gap[k] = static_cast<float>(feature.d_gap(k));
      }
    }
    Eigen::VectorXd q_init = paths[c].front(), q_goal = paths[c].back();
    for (int d = 0; d < dof; ++d) {
      q_init(d) += 0.02 * unit(random);
      q_goal(d) += 0.02 * unit(random);
      segments[c].q_init[d] = static_cast<float>(q_init(d));
      segments[c].q_goal[d] = static_cast<float>(q_goal(d));
    }
    state.setPositions(q1);
    pose_t tool_goal = compose(forward_kinematics(state).frameFromLink(tool), robot.link_from_tool);
    tool_goal.position += Vector3{0.05, -0.03, 0.02};
    segments[c].tool_goal = cuda_detail::pack_pose(tool_goal);
    paths[c].push_back(q_init);
    paths[c].push_back(q_goal);
    std::vector<Eigen::VectorXd> path(paths[c].begin(), paths[c].begin() + steps);
    motion_detail::path_evaluation_t const cpu = motion_detail::evaluate_motion_path(
        scene, robot, attachment, config, path, q_init, q_goal, tool_goal,
        grasped ? &alm : nullptr);
    paths[c].resize(steps);
    // Kept for the comparison below.
    static std::vector<motion_detail::path_evaluation_t> expected;
    if (c == 0)
      expected.clear();
    expected.push_back(cpu);
    if (c + 1 < count)
      continue;

    // The device evaluation from the same features.
    motion_layout_t* device_layout = upload(std::vector<motion_layout_t>{tables.layout});
    motion_pair_t* device_pairs = upload(tables.pairs);
    motion_key_t* device_keys = upload(tables.keys);
    segment_t* device_segments = upload(segments);
    cuda_query_result_t* device_results = upload(results);
    float* device_duals = upload(duals);
    motion_sample_t* device_samples = nullptr;
    motion_collision_t* device_collision = nullptr;
    float *device_violations = nullptr, *device_costs = nullptr, *device_grads = nullptr;
    check(cudaMalloc(&device_samples, count * steps * sizeof(motion_sample_t)));
    check(cudaMalloc(&device_collision, count * steps * sizeof(motion_collision_t)));
    check(cudaMalloc(&device_violations, count * steps * key_count * sizeof(float)));
    check(cudaMalloc(&device_costs, count * sizeof(float)));
    check(cudaMalloc(&device_grads, count * steps * dof * sizeof(float)));
    kinematics_kernel<<<(count * steps + 63) / 64, 64>>>(device_layout, device_segments,
                                                         device_samples);
    collision_kernel<<<(count * steps + 3) / 4, 128>>>(
        device_layout, device_pairs, device_keys, pair_count, key_count, device_samples,
        device_results, grasped ? device_duals : nullptr, 50.f, device_violations,
        device_collision);
    path_kernel<<<1, 32>>>(device_layout, device_segments, device_collision, device_costs,
                           device_grads);
    check(cudaGetLastError());
    std::vector<float> const costs = download(device_costs, count);
    std::vector<float> const grads = download(device_grads, count * steps * dof);
    std::vector<float> const violations = download(device_violations, count * steps * key_count);
    std::vector<motion_collision_t> const collision = download(device_collision, count * steps);
    for (void* pointer : std::initializer_list<void*>{
             device_layout, device_pairs, device_keys, device_segments, device_results,
             device_duals, device_samples, device_collision, device_violations, device_costs,
             device_grads})
      cudaFree(pointer);

    double cost_error = 0, grad_error = 0, violation_error = 0;
    int flagged_absent = 0, active_keys = 0;
    for (int e = 0; e < count; ++e) {
      motion_detail::path_evaluation_t const& cpu_eval = expected[e];
      double const cost_scale = 1.0 + std::abs(cpu_eval.cost);
      cost_error = std::max(cost_error, std::abs(costs[e] - cpu_eval.cost) / cost_scale);
      double const grad_scale = 1.0 + cpu_eval.grad.cwiseAbs().maxCoeff();
      for (int i = 0; i < steps * dof; ++i)
        grad_error = std::max(grad_error,
                              std::abs(grads[e * steps * dof + i] - cpu_eval.grad(i)) / grad_scale);
      // The worst violation: the earliest sample with the largest value.
      float best = 0;
      int best_t = -1, best_pair = -1;
      for (int t = 0; t < steps; ++t)
        if (collision[e * steps + t].max_violation > best) {
          best = collision[e * steps + t].max_violation;
          best_t = t;
          best_pair = collision[e * steps + t].violation_pair;
        }
      require(std::abs(best - cpu_eval.max_collision_violation) < 1e-4);
      if (cpu_eval.max_collision_violation > 1e-3) {
        require(best_t == cpu_eval.collision_sample);
        motion_key_t const& key = tables.keys[tables.pairs[best_pair].key];
        require(EntityId{key.first} == cpu_eval.collision_first &&
                EntityId{key.second} == cpu_eval.collision_second);
      }
      if (!grasped)
        continue;
      for (int t = 0; t < steps; ++t)
        for (int k = 0; k < key_count; ++k) {
          motion_key_t const& key = tables.keys[k];
          float const c_device = violations[(e * steps + t) * key_count + k];
          auto const found = cpu_eval.collision_violations.find(
              {t, EntityId{std::min(key.first, key.second)},
               EntityId{std::max(key.first, key.second)}});
          if (found == cpu_eval.collision_violations.end()) {
            // Absent on the CPU: no evaluated pair, or every pair culled,
            // which needs a negative violation and a zero multiplier.
            require(c_device == -std::numeric_limits<float>::infinity() ||
                    (c_device < 0.f && duals[t * key_count + k] == 0.f));
            flagged_absent += c_device != -std::numeric_limits<float>::infinity();
            continue;
          }
          active_keys += duals[t * key_count + k] + 50.f * c_device > 0.f;
          double const difference = std::abs(c_device - found->second);
          // A culled deepest pair leaves the CPU a shallower one; both are
          // then negative with a zero multiplier.
          if (difference > 1e-4)
            require(c_device < 0.f && found->second < 0.0 && duals[t * key_count + k] == 0.f);
          else
            violation_error = std::max(violation_error, difference);
        }
    }
    std::printf("%s: %d pairs, %d keys; max scaled errors: cost %.2e, gradient %.2e, key "
                "violations %.2e; %d keys culled by the CPU, %d active PHR terms\n",
                grasped ? "grasped with ALM" : "free", pair_count, key_count, cost_error,
                grad_error, violation_error, flagged_absent, active_keys);
    require(cost_error < 1e-4 && grad_error < 1e-3);
    require(!grasped || active_keys > 0);
  }
}

} // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::puts("no CUDA device; skipping motion path test");
    return 77;
  }
  std::mt19937 random{23};
  run(false, random);
  run(true, random);
}
