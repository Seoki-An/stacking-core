#include "../../src/planner/cuda/motion_refiner_access.hpp"
#include "motion_fixture.hpp"

#include <stacking_core/cuda/context.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <source_location>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace stacking_core;

void require(bool condition,
             std::source_location location = std::source_location::current()) {
  if (!condition)
    throw std::runtime_error("motion solver test requirement failed at line " +
                             std::to_string(location.line()));
}

motion_request_t request_of(motion_fixture::problem_t const& fixture,
                                 std::vector<motion_waypoint_t> waypoints) {
  if (fixture.attachment.has_value())
    return {grasped_motion_problem_t{fixture.scene, fixture.robot, *fixture.attachment,
                                     std::move(waypoints)},
            fixture.config};
  return {free_motion_problem_t{fixture.scene, fixture.robot, std::move(waypoints)},
          fixture.config};
}

void evaluation(CudaMotionSolver& solver, bool grasped, std::mt19937& random) {
  motion_fixture::problem_t const fixture = motion_fixture::make_problem(EXCAVATOR_URDF, grasped);
  int const steps = 12, dof = static_cast<int>(fixture.q0.size());
  std::uniform_real_distribution<Scalar> unit(-1.0, 1.0);
  std::vector<motion_detail::segment_setup_t> setups;
  for (int c = 0; c < 6; ++c) {
    motion_detail::segment_setup_t setup;
    for (int t = 0; t < steps; ++t) {
      Eigen::VectorXd q = fixture.q0 + (fixture.q1 - fixture.q0) * (t / (steps - 1.0));
      for (int d = 0; d < dof; ++d)
        q(d) += 0.05 * unit(random);
      setup.path.push_back(q);
    }
    setup.q_init = setup.path.front();
    setup.q_goal = setup.path.back();
    KinematicState state = fixture.robot.initial_state;
    state.setPositions(fixture.q1);
    setup.tool_goal = compose(forward_kinematics(state).frameFromLink(fixture.tool),
                              fixture.robot.link_from_tool);
    setups.push_back(std::move(setup));
  }
  std::vector<cuda_detail::motion_device_evaluation_t> const device =
      cuda_motion_solver_access_t::evaluate(solver, request_of(fixture, {}), setups);
  double cost_error = 0, grad_error = 0, violation_error = 0;
  for (std::size_t c = 0; c < setups.size(); ++c) {
    // The device evaluates the initial path in the first ALM round, with
    // zero multipliers, when the ALM is enabled.
    motion_planning_config_t const& config = fixture.config;
    planner_detail::collision_alm_state_t const alm{
        .beta = config.collision_alm_beta_init > 0.0 ? config.collision_alm_beta_init
                                                     : config.collision_weight,
        .duals = {}};
    motion_detail::path_evaluation_t const cpu = motion_detail::evaluate_motion_path(
        fixture.scene, fixture.robot, fixture.attachment, config, setups[c].path,
        setups[c].q_init, setups[c].q_goal, setups[c].tool_goal,
        config.collision_alm_enabled ? &alm : nullptr);
    require(std::isfinite(device[c].cost));
    cost_error = std::max(cost_error, std::abs(device[c].cost - cpu.cost) / (1 + std::abs(cpu.cost)));
    double const scale = 1 + cpu.grad.cwiseAbs().maxCoeff();
    for (int i = 0; i < steps * dof; ++i)
      grad_error = std::max(grad_error, std::abs(device[c].grad[i] - cpu.grad(i)) / scale);
    violation_error =
        std::max(violation_error, std::abs(device[c].max_violation - cpu.max_collision_violation));
  }
  std::printf("%s evaluation through device queries: max scaled errors cost %.2e, gradient "
              "%.2e; largest violation %.2e\n",
              grasped ? "grasped" : "free", cost_error, grad_error, violation_error);
  require(cost_error < 1e-4 && grad_error < 1e-3 && violation_error < 1e-4);
}

void solves(CudaMotionSolver& solver) {
  std::vector<motion_fixture::problem_t> fixtures;
  std::vector<motion_request_t> requests;
  std::mt19937 random{41};
  std::uniform_real_distribution<Scalar> unit(-1.0, 1.0);
  for (bool grasped : {false, true}) {
    motion_fixture::problem_t fixture =
        motion_fixture::make_problem(EXCAVATOR_URDF, grasped, 0.5);
    // A feasible variant: obstacles out of the arm's way, no cube on the tool
    // link, and a tighter margin.
    fixture.robot.collision_bodies.pop_back();
    fixture.robot.self_collision_pairs.clear();
    fixture.config.collision_margin = 0.05;
    fixture.config.collision_alm_enabled = true;
    fixture.config.max_iters = 100;
    fixtures.push_back(std::move(fixture));
  }
  for (motion_fixture::problem_t const& fixture : fixtures)
    for (int c = 0; c < 4; ++c) {
      Eigen::VectorXd middle = 0.5 * (fixture.q0 + fixture.q1), goal = fixture.q1;
      for (int d = 0; d < middle.size(); ++d) {
        middle(d) += 0.1 * unit(random);
        goal(d) += 0.1 * unit(random);
      }
      requests.push_back(request_of(fixture, {{joint_goal_t{middle, false}, 10},
                                              {joint_goal_t{goal, false}, 12}}));
    }
  cuda_motion_profile_t profile;
  std::vector<motion_result_t> const gpu = solver.solve(requests, &profile);
  int agree = 0;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    motion_result_t const cpu =
        std::holds_alternative<free_motion_problem_t>(requests[i].problem)
            ? solve_free_motion(std::get<free_motion_problem_t>(requests[i].problem),
                                requests[i].config)
            : solve_grasped_motion(std::get<grasped_motion_problem_t>(requests[i].problem),
                                   requests[i].config);
    double distance = 0;
    bool const comparable = cpu.trajectory.samples.size() == gpu[i].trajectory.samples.size();
    if (comparable)
      for (std::size_t s = 0; s < cpu.trajectory.samples.size(); ++s)
        distance = std::max(distance, (cpu.trajectory.samples[s].robot.positions -
                                       gpu[i].trajectory.samples[s].robot.positions)
                                          .cwiseAbs()
                                          .maxCoeff());
    agree += cpu.status == gpu[i].status;
    std::printf("call %zu (%s): CPU %s in %d iterations; GPU %s in %d iterations; max joint "
                "difference %.2e\n",
                i, std::holds_alternative<free_motion_problem_t>(requests[i].problem) ? "free"
                                                                                       : "grasped",
                cpu.status == solve_status_e::success ? "feasible" : cpu.failure.code.c_str(),
                cpu.solver.iters,
                gpu[i].status == solve_status_e::success ? "feasible"
                                                         : gpu[i].failure.code.c_str(),
                gpu[i].solver.iters, comparable ? distance : -1.0);
  }
  std::printf("%d of %zu statuses agree; %d waves, %d rounds, %d fallback segments, %d CPU "
              "calls; host %.3f s, device %.3f s\n",
              agree, requests.size(), profile.waves, profile.rounds, profile.fallback_segments,
              profile.cpu_calls, profile.host_seconds, profile.device_seconds);
  require(agree == static_cast<int>(requests.size()));

  // Planner threads through the batching solver: whatever the batches, each
  // call's result equals the one-batch result bit for bit.
  motion_solver_t const batched = make_cuda_motion_solver();
  std::vector<motion_result_t> threaded(requests.size());
  std::vector<std::thread> threads;
  for (std::size_t i = 0; i < requests.size(); ++i)
    threads.emplace_back([&, i] { threaded[i] = batched(requests[i].problem, requests[i].config); });
  for (std::thread& thread : threads)
    thread.join();
  for (std::size_t i = 0; i < requests.size(); ++i) {
    require(threaded[i].status == gpu[i].status &&
            threaded[i].solver.iters == gpu[i].solver.iters &&
            threaded[i].trajectory.samples.size() == gpu[i].trajectory.samples.size());
    for (std::size_t t = 0; t < gpu[i].trajectory.samples.size(); ++t)
      require(threaded[i].trajectory.samples[t].robot.positions ==
              gpu[i].trajectory.samples[t].robot.positions);
  }
  std::puts("concurrent calls through the batching solver reproduce the batch bitwise");
}

} // namespace

int main() {
  if (cuda_devices().empty()) {
    std::puts("no CUDA device; skipping motion solver test");
    return 77;
  }
  CudaMotionSolver solver;
  std::mt19937 random{37};
  evaluation(solver, false, random);
  evaluation(solver, true, random);
  solves(solver);
}
