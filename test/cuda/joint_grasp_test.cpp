#include "../../src/planner/cuda/refiner_access.hpp"
#include "../../src/planner/grasp/evaluation.hpp"
#include "grasp_fixture.hpp"

#include <stacking_core/cuda/context.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <source_location>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace stacking_core;

void require(bool condition,
             std::source_location location = std::source_location::current()) {
  if (!condition)
    throw std::runtime_error("joint grasp test requirement failed at line " +
                             std::to_string(location.line()));
}

struct max_error_t {
  char const* name;
  double max = 0.0;
  void add(double actual, double expected, double tol) {
    double const error = std::abs(actual - expected) / (1.0 + std::abs(expected));
    max = std::max(max, error);
    if (!(error < tol))
      throw std::runtime_error(std::string{name} + " error " + std::to_string(error) +
                               " exceeds " + std::to_string(tol));
  }
};

// A free-flying 6-DoF arm: x, y, z slides, then z, y, x hinges, whose last
// link carries the grasp frame.
KinematicState free_flyer() {
  std::vector<kinematic_link_t> links;
  std::vector<kinematic_joint_t> joints;
  links.push_back({.id = LinkId{1}, .name = "root"});
  for (std::uint64_t i = 0; i < 6; ++i) {
    links.push_back({.id = LinkId{i + 2}, .name = "link" + std::to_string(i)});
    Vector3 axis = Vector3::Zero();
    axis(i < 3 ? static_cast<Eigen::Index>(i) : static_cast<Eigen::Index>(5 - i)) = 1.0;
    joints.push_back(kinematic_joint_t{
        .id = JointId{i + 1},
        .name = "joint" + std::to_string(i),
        .type = i < 3 ? joint_type_e::prismatic : joint_type_e::revolute,
        .parent = LinkId{i + 1},
        .child = LinkId{i + 2},
        .parent_from_child_zero = {},
        .axis = axis,
        .limit = i < 3 ? joint_limit_t{-2.0, 2.0} : joint_limit_t{-3.0, 3.0},
        .mimic = std::nullopt});
  }
  auto model = std::make_shared<KinematicModel>(
      kinematic_model_config_t{.links = std::move(links), .joints = std::move(joints)});
  return KinematicState{FrameId{1}, model};
}

LinkId const tool{7};
pose_t const link_from_grasp = grasp_fixture::rotated({0.01, -0.02, 0.05}, 0.3, {1, 2, 0});

// Joints placing the grasp frame at frame_from_grasp.
Eigen::VectorXd joints_at(pose_t const& frame_from_grasp) {
  pose_t const tool_pose = compose(frame_from_grasp, inverse(link_from_grasp));
  Vector3 const angles = tool_pose.orientation.toRotationMatrix().eulerAngles(2, 1, 0);
  Eigen::VectorXd q(6);
  q << tool_pose.position, angles;
  return q;
}

} // namespace

int main() {
  if (cuda_devices().empty()) {
    std::puts("no CUDA device; skipping joint grasp test");
    return 77;
  }
  grasp_problem_t const fixture = grasp_fixture::problem();
  grasp_generation_config_t config;
  config.separate_margin = 0.003;
  config.plane_separate_margin = 0.002;
  config.contact_margin = 0.003;
  config.trust_region.max_iters = 100;
  config.alm.max_iters = 20;
  config.force.enabled = true;
  config.force.solver = grasp_force_solver_e::cone_admm;

  std::mt19937 random{11};
  std::uniform_real_distribution<Scalar> unit(-1.0, 1.0);
  KinematicState const robot = free_flyer();
  phase_scene_t const& ref = fixture.phases.front();
  phase_scene_t const& second = fixture.phases[1];
  pose_t const phase_from_ref = compose(second.scene.body(second.target).frameFromBody(),
                                        inverse(ref.scene.body(ref.target).frameFromBody()));
  // A seed grasp near the target, and the second phase's joints near the
  // same target-relative grasp; single-phase problems keep the first phase.
  auto random_problem = [&](bool two_phases) {
    grasp_t const seed{
        .frame_from_grasp = grasp_fixture::rotated(
            {0.02 * unit(random), 0.02 * unit(random), 0.02 * unit(random)},
            0.4 * unit(random), {unit(random), unit(random), unit(random)}),
        .opening = 0.02 * unit(random),
    };
    joint_grasp_problem_t problem{
        .grasp = {.phases = {ref}, .gripper = fixture.gripper, .seed = seed},
        .initial_states = {robot},
        .grasp_link = tool,
        .link_from_grasp = link_from_grasp,
    };
    problem.initial_states[0].setPositions(joints_at(seed.frame_from_grasp));
    if (two_phases) {
      pose_t moved = compose(phase_from_ref, seed.frame_from_grasp);
      moved.position += 0.01 * Vector3{unit(random), unit(random), unit(random)};
      KinematicState state = robot;
      state.setPositions(joints_at(moved));
      problem.grasp.phases.push_back(second);
      problem.initial_states.push_back(std::move(state));
    }
    return problem;
  };
  CudaGraspRefiner refiner;

  // Device evaluations against evaluate_joint at the starting variables.
  std::vector<joint_grasp_problem_t> problems;
  for (int i = 0; i < 24; ++i)
    problems.push_back(random_problem(i % 3 != 0));
  std::vector<cuda_detail::joint_device_evaluation_t> const device =
      cuda_grasp_refiner_access_t::evaluate_joint(refiner, problems, config);
  max_error_t objective{"objective"}, gradient{"gradient"}, score{"score"},
      row_value{"row value"}, row_jac{"row Jacobian"}, eq_value{"consistency"},
      eq_jac{"consistency Jacobian"};
  int culled = 0;
  for (std::size_t i = 0; i < problems.size(); ++i) {
    Eigen::VectorXd const x = grasp_detail::initial_joint_variables(problems[i]);
    grasp_detail::joint_evaluation_t const cpu =
        grasp_detail::evaluate_joint(problems[i], config, x);
    require(cpu.finite());
    cuda_detail::joint_device_evaluation_t const& gpu = device[i];
    Eigen::Index const dim = x.size();
    require(gpu.grad.size() == static_cast<std::size_t>(dim));
    require(gpu.c_ineq.size() == static_cast<std::size_t>(cpu.c_ineq.size()));
    // The CPU keeps evaluate_grasp's zero equality row first.
    require(gpu.c_eq.size() + 1 == static_cast<std::size_t>(cpu.c_eq.size()));
    objective.add(gpu.objective, cpu.objective, 1e-5);
    score.add(gpu.score, cpu.score, 1e-5);
    for (Eigen::Index k = 0; k < dim; ++k)
      gradient.add(gpu.grad[k], cpu.grad(k), 1e-3);
    for (Eigen::Index r = 0; r < cpu.c_ineq.size(); ++r) {
      float const* jac = gpu.jac_ineq.data() + r * dim;
      if (gpu.c_ineq[r] == -1e-9f && std::all_of(jac, jac + dim, [](float v) { return v == 0.f; })) {
        // Culled at the seed margin: the exhaustive CPU row is inactive.
        ++culled;
        require(cpu.c_ineq(r) < 0.0);
        continue;
      }
      row_value.add(gpu.c_ineq[r], cpu.c_ineq(r), 1e-5);
      for (Eigen::Index k = 0; k < dim; ++k)
        row_jac.add(jac[k], cpu.jac_ineq(r, k), 1e-4);
    }
    for (std::size_t r = 0; r < gpu.c_eq.size(); ++r) {
      eq_value.add(gpu.c_eq[r], cpu.c_eq(r + 1), 1e-5);
      for (Eigen::Index k = 0; k < dim; ++k)
        eq_jac.add(gpu.jac_eq[r * dim + k], cpu.jac_eq(r + 1, k), 1e-4);
    }
  }
  std::printf("evaluation: %zu problems, %d culled rows; max scaled errors: objective %.2e, "
              "gradient %.2e, score %.2e, rows %.2e, row Jacobians %.2e, consistency %.2e, "
              "consistency Jacobians %.2e\n",
              problems.size(), culled, objective.max, gradient.max, score.max, row_value.max,
              row_jac.max, eq_value.max, eq_jac.max);

  // Lockstep solves against solve_joint_grasp from the same starts.
  std::vector<joint_grasp_problem_t> solved;
  for (int i = 0; i < 8; ++i)
    solved.push_back(random_problem(i % 4 != 0));
  cuda_grasp_refinement_profile_t profile;
  std::vector<joint_grasp_result_t> const results = refiner.solve_joint(solved, config, &profile);
  require(results.size() == solved.size());
  int agree = 0, feasible = 0;
  for (std::size_t i = 0; i < solved.size(); ++i) {
    joint_grasp_result_t const cpu = solve_joint_grasp(solved[i], config);
    joint_grasp_result_t const& gpu = results[i];
    require(gpu.candidates.size() == 1);
    joint_grasp_candidate_t const& a = cpu.candidates.front();
    joint_grasp_candidate_t const& b = gpu.candidates.front();
    agree += cpu.status == gpu.status;
    feasible += gpu.status == solve_status_e::success;
    double distance = 0.0;
    for (std::size_t p = 0; p < a.positions.size(); ++p)
      distance = std::max(distance, (a.positions[p] - b.positions[p]).cwiseAbs().maxCoeff());
    std::printf("problem %zu (%zu phases): CPU %s score %.4f in %d iterations; GPU %s score "
                "%.4f in %d iterations; max joint difference %.2e\n",
                i, solved[i].initial_states.size(),
                cpu.status == solve_status_e::success ? "feasible" : "infeasible",
                a.grasp.score, a.grasp.solver.iters,
                gpu.status == solve_status_e::success ? "feasible" : "infeasible", b.grasp.score,
                b.grasp.solver.iters, distance);
  }
  std::printf("%d of %zu statuses agree, %d feasible on the GPU; %d rounds, setup %.3f s, "
              "device %.3f s, validation %.3f s\n",
              agree, solved.size(), feasible, profile.rounds, profile.setup_seconds,
              profile.device_seconds, profile.validation_seconds);
  require(agree >= static_cast<int>(solved.size()) - 1);
}
