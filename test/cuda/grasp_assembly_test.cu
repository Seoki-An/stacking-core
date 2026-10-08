#include "../../src/cuda/packing.hpp"
#include "../../src/planner/cuda/assembly.cuh"
#include "../../src/planner/grasp/evaluation.hpp"
#include "../../src/planner/grasp/force.hpp"

#include <stacking_core/geometry/plane.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <random>
#include <source_location>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace stacking_core;
using cuda_detail::grasp_assembly_t;
using cuda_detail::grasp_force_contact_t;
using cuda_detail::grasp_force_feature_t;
using cuda_detail::grasp_hand_body_t;
using cuda_detail::grasp_max_target_slots;
using cuda_detail::grasp_terms_t;

constexpr int state_floats = 5 * grasp_max_target_slots * 8;

void require(bool condition,
             std::source_location location = std::source_location::current()) {
  if (!condition)
    throw std::runtime_error("grasp assembly test requirement failed at line " +
                             std::to_string(location.line()));
}

void check(cudaError_t error) {
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}

struct case_t {
  cuda_pose_t frame_from_grasp;
  float opening;
};

struct output_t {
  grasp_terms_t terms;
  float force_cost;
  cuda_detail::mat_t<7> grad;
  cuda_detail::grasp_row_t rows[grasp_max_target_slots + 4];
  grasp_force_feature_t force[grasp_max_target_slots];
  grasp_force_contact_t packed[grasp_max_target_slots];
};

__global__ void assembly_kernel(grasp_assembly_t const* assembly, case_t const* cases,
                                int count, grasp_hand_body_t const* hands,
                                cuda_query_result_t const* pairs, float const* state,
                                output_t* outputs) {
  int const index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count)
    return;
  grasp_assembly_t const& a = *assembly;
  output_t& out = outputs[index];
  out.terms = cuda_detail::assemble_grasp(
      a, cases[index].frame_from_grasp, cases[index].opening,
      hands + index * cuda_detail::grasp_hand_max_bodies, pairs + index * a.pair_count,
      out.rows, out.force);
  out.grad = out.terms.grad;
  out.force_cost = cuda_detail::grasp_force_envelope(
      a, out.force, out.terms.force_count, state + index * state_floats, out.grad);
  for (int i = 0; i < out.terms.force_count; ++i)
    out.packed[i] = cuda_detail::grasp_force_contact(a, out.force[i]);
}

pose_t rotated(Vector3 position, Scalar angle, Vector3 axis) {
  return pose_t{position, Quaternion{Eigen::AngleAxis<Scalar>{angle, axis.normalized()}}};
}

geometry_config_t cube(std::uint64_t id, Scalar half, pose_t body_from_geometry) {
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

std::shared_ptr<BodyModel const> model(std::uint64_t id, std::vector<geometry_config_t> geometries) {
  return std::make_shared<BodyModel>(body_model_config_t{
      .id = BodyModelId{id}, .inertial = std::nullopt, .geometries = std::move(geometries)});
}

// A parallel gripper whose fingers hold a pad and two teeth each, with a
// role-less finger geometry and palm.
gripper_model_t gripper() {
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
grasp_problem_t problem() {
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

cuda_query_result_t pack_feature(diffable_contact_feature_t const& feature) {
  cuda_query_result_t out;
  out.gap = cuda_detail::pack_scalar(feature.gap);
  for (int r = 0; r < 3; ++r) {
    out.point_second[r] = cuda_detail::pack_scalar(feature.point_second[r]);
    out.normal[r] = cuda_detail::pack_scalar(feature.normal[r]);
    for (int c = 0; c < 12; ++c) {
      out.d_point_second[12 * r + c] = cuda_detail::pack_scalar(feature.d_point_second(r, c));
      out.d_normal[12 * r + c] = cuda_detail::pack_scalar(feature.d_normal(r, c));
    }
  }
  for (int c = 0; c < 12; ++c)
    out.d_gap[c] = cuda_detail::pack_scalar(feature.d_gap(c));
  return out;
}

struct max_error_t {
  double max = 0.0;
  void add(double actual, double expected, double tol) {
    double const scaled = std::abs(actual - expected) / (1.0 + std::abs(expected));
    max = std::max(max, scaled);
    require(scaled < tol);
  }
};

} // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::puts("no CUDA device; skipping grasp assembly test");
    return 77;
  }
  grasp_problem_t const problem_value = problem();
  grasp_generation_config_t config;
  config.cost.flatness = 0.5;
  config.force.enabled = true;
  config.force.solver = grasp_force_solver_e::cone_admm;
  grasp_assembly_t const assembly = cuda_detail::pack_grasp_assembly(problem_value, config);
  require(assembly.slot_count == 8);
  require(assembly.pair_count == 16);
  require(assembly.plane_count == 2);
  grasp_detail::grasp_layout_t const layout = grasp_detail::make_grasp_layout(problem_value);
  Vector3 const center =
      problem_value.phases.front().scene.body(EntityId{1}).frameFromBody().position;
  std::array<Vector6, 5> const wrenches =
      grasp_detail::disturbance_wrenches(config.force.wrench_scale);

  std::mt19937 random{5};
  std::uniform_real_distribution<Scalar> unit(-1.0, 1.0);
  int const count = 48;
  std::vector<grasp_t> grasps;
  std::vector<grasp_detail::grasp_evaluation_t> expected;
  std::vector<case_t> cases;
  std::vector<grasp_hand_body_t> hands(count * cuda_detail::grasp_hand_max_bodies);
  std::vector<cuda_query_result_t> pairs;
  std::vector<float> state(count * state_floats, 0.f);
  std::vector<std::vector<Matrix36>> jacobians(count);
  std::vector<std::vector<Scalar>> diags(count);
  for (int i = 0; i < count; ++i) {
    grasp_t const grasp{
        .frame_from_grasp = rotated({0.01 * unit(random), 0.01 * unit(random), 0.01 * unit(random)},
                                    0.25 * unit(random),
                                    {unit(random), unit(random), unit(random)}),
        .opening = 0.02 * unit(random),
    };
    grasp_detail::grasp_features_t features = grasp_detail::collect_grasp_features(
        problem_value, config, grasp, layout, std::numeric_limits<Scalar>::infinity());
    for (std::size_t b = 0; b < features.target_hand.size(); ++b) {
      grasp_hand_body_t& hand = hands[i * cuda_detail::grasp_hand_max_bodies + b];
      hand.frame_from_body = cuda_detail::pack_pose(features.target_hand[b].body.frameFromBody());
      for (int r = 0; r < 6; ++r)
        for (int c = 0; c < 7; ++c)
          hand.jac.v[7 * r + c] = cuda_detail::pack_scalar(features.target_hand[b].jac(r, c));
    }
    for (grasp_detail::grasp_target_pairs_t const& slot : features.target)
      for (diffable_contact_feature_t const& feature : slot.features)
        pairs.push_back(pack_feature(feature));
    grasp_detail::grasp_evaluation_t eval =
        grasp_detail::assemble_grasp_evaluation(problem_value, config, grasp, std::move(features));
    require(eval.finite());

    // The ADMM forces of refine_admm, as force kernel states.
    std::vector<grasp_contact_t const*> force_contacts;
    for (grasp_contact_t const& contact : eval.contacts)
      if (contact.force.has_value())
        force_contacts.push_back(&contact);
    for (grasp_contact_t const* contact : force_contacts) {
      jacobians[i].push_back(grasp_detail::contact_jacobian(
          contact->feature.point_second, contact->feature.normal, center));
      diags[i].push_back(config.force.rho + config.force.weight.complementarity *
                                                contact->feature.gap * contact->feature.gap);
    }
    std::size_t const contacts = force_contacts.size();
    for (std::size_t w = 0; w < 5; ++w) {
      grasp_detail::admm_forces_t const solved =
          grasp_detail::solve_admm_forces(jacobians[i], diags[i], wrenches[w], config.force);
      for (std::size_t c = 0; c < contacts; ++c) {
        float* row = state.data() + i * state_floats + 8 * (w * contacts + c);
        row[0] = static_cast<float>(solved.forces[c][0]);
        row[1] = static_cast<float>(solved.forces[c][1]);
        row[3] = static_cast<float>(solved.forces[c][2]);
      }
    }
    grasps.push_back(grasp);
    expected.push_back(std::move(eval));
    cases.push_back({cuda_detail::pack_pose(grasp.frame_from_grasp),
                     static_cast<float>(grasp.opening)});
  }
  require(pairs.size() == static_cast<std::size_t>(count * assembly.pair_count));

  grasp_assembly_t* device_assembly = nullptr;
  case_t* device_cases = nullptr;
  grasp_hand_body_t* device_hands = nullptr;
  cuda_query_result_t* device_pairs = nullptr;
  float* device_state = nullptr;
  output_t* device_outputs = nullptr;
  check(cudaMalloc(&device_assembly, sizeof(grasp_assembly_t)));
  check(cudaMalloc(&device_cases, cases.size() * sizeof(case_t)));
  check(cudaMalloc(&device_hands, hands.size() * sizeof(grasp_hand_body_t)));
  check(cudaMalloc(&device_pairs, pairs.size() * sizeof(cuda_query_result_t)));
  check(cudaMalloc(&device_state, state.size() * sizeof(float)));
  check(cudaMalloc(&device_outputs, count * sizeof(output_t)));
  check(cudaMemcpy(device_assembly, &assembly, sizeof(grasp_assembly_t), cudaMemcpyHostToDevice));
  check(cudaMemcpy(device_cases, cases.data(), cases.size() * sizeof(case_t),
                   cudaMemcpyHostToDevice));
  check(cudaMemcpy(device_hands, hands.data(), hands.size() * sizeof(grasp_hand_body_t),
                   cudaMemcpyHostToDevice));
  check(cudaMemcpy(device_pairs, pairs.data(), pairs.size() * sizeof(cuda_query_result_t),
                   cudaMemcpyHostToDevice));
  check(cudaMemcpy(device_state, state.data(), state.size() * sizeof(float),
                   cudaMemcpyHostToDevice));
  assembly_kernel<<<(count + 31) / 32, 32>>>(device_assembly, device_cases, count, device_hands,
                                             device_pairs, device_state, device_outputs);
  check(cudaGetLastError());
  std::vector<output_t> outputs(count);
  check(cudaMemcpy(outputs.data(), device_outputs, count * sizeof(output_t),
                   cudaMemcpyDeviceToHost));
  cudaFree(device_assembly);
  cudaFree(device_cases);
  cudaFree(device_hands);
  cudaFree(device_pairs);
  cudaFree(device_state);
  cudaFree(device_outputs);

  max_error_t objective, gradient, score, row_value, row_jac, force_jac;
  for (int i = 0; i < count; ++i) {
    output_t const& out = outputs[i];
    grasp_detail::grasp_evaluation_t const& eval = expected[i];
    int const rows = assembly.slot_count + 4;
    require(eval.c_ineq.size() - eval.obstacle_rows == rows);
    // Both pads and the force-contributing teeth.
    require(out.terms.force_count == 5);
    require(out.terms.force_count == static_cast<int>(jacobians[i].size()));
    require(out.force_cost > 0.f);
    objective.add(out.terms.objective + out.force_cost, eval.objective, 1e-5);
    score.add(out.terms.score, eval.score, 1e-5);
    for (int k = 0; k < 7; ++k)
      gradient.add(out.grad.v[k], eval.grad(k), 1e-4);
    for (int r = 0; r < rows; ++r) {
      Eigen::Index const row = eval.obstacle_rows + r;
      row_value.add(out.rows[r].value, eval.c_ineq(row), 1e-6);
      for (int k = 0; k < 7; ++k)
        row_jac.add(out.rows[r].jac.v[k], eval.jac_ineq(row, k), 1e-6);
    }
    for (int c = 0; c < out.terms.force_count; ++c) {
      for (int k = 0; k < 18; ++k)
        force_jac.add(out.packed[c].jac[k], jacobians[i][c](k / 6, k % 6), 1e-5);
      force_jac.add(out.packed[c].diag, diags[i][c], 1e-5);
    }
  }
  std::printf("grasp assembly matches the CPU; max scaled errors: objective %.2e, "
              "gradient %.2e, score %.2e, rows %.2e, row Jacobians %.2e, force "
              "Jacobians %.2e\n",
              objective.max, gradient.max, score.max, row_value.max, row_jac.max,
              force_jac.max);
}
