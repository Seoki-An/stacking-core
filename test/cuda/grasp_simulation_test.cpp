#include "grasp_fixture.hpp"

#include <stacking_core/cuda/context.hpp>
#include <stacking_core/planner/cuda_grasp_refiner.hpp>

#include <chrono>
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
    throw std::runtime_error("grasp simulation test requirement failed at line " +
                             std::to_string(location.line()));
}

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

} // namespace

int main() {
  if (cuda_devices().empty()) {
    std::puts("no CUDA device; skipping grasp simulation test");
    return 77;
  }
  grasp_problem_t const fixture = grasp_fixture::problem();
  grasp_simulation_config_t config;
  config.target_contact_margin = 0.003;
  config.obstacle_margin = 0.003;
  config.plane_obstacle_margin = 0.002;

  std::mt19937 random{13};
  std::uniform_real_distribution<Scalar> unit(-1.0, 1.0);
  std::vector<grasp_simulation_problem_t> problems;
  for (int i = 0; i < 16; ++i) {
    problems.push_back(grasp_simulation_problem_t{
        .phase = fixture.phases.front(),
        .gripper = fixture.gripper,
        .initial_grasp =
            grasp_t{.frame_from_grasp = grasp_fixture::rotated(
                        {0.01 * unit(random), 0.01 * unit(random), 0.01 * unit(random)},
                        0.2 * unit(random), {unit(random), unit(random), unit(random)}),
                    .opening = 0.02 + 0.005 * unit(random)},
    });
  }
  CudaGraspRefiner refiner;
  auto const gpu_start = std::chrono::steady_clock::now();
  std::vector<grasp_simulation_result_t> const gpu = refiner.simulate(problems, config);
  double const gpu_seconds = seconds_since(gpu_start);
  auto const cpu_start = std::chrono::steady_clock::now();
  std::vector<grasp_simulation_result_t> const cpu = simulate_grasp_batch(problems, config, 1);
  double const cpu_seconds = seconds_since(cpu_start);
  require(gpu.size() == problems.size());
  int agree = 0, feasible = 0;
  for (std::size_t i = 0; i < problems.size(); ++i) {
    require(gpu[i].trajectory.size() == static_cast<std::size_t>(config.steps));
    agree += gpu[i].status == cpu[i].status;
    feasible += cpu[i].status == solve_status_e::success;
    std::printf("grasp %zu: CPU %s (%s) |v| %.2e; GPU %s (%s) |v| %.2e; final grasp distance "
                "%.2e m, %.2e rad, opening %.2e\n",
                i, cpu[i].status == solve_status_e::success ? "accepted" : "rejected",
                cpu[i].failure.code.c_str(), cpu[i].terminal_velocity_norm,
                gpu[i].status == solve_status_e::success ? "accepted" : "rejected",
                gpu[i].failure.code.c_str(), gpu[i].terminal_velocity_norm,
                (cpu[i].grasp.frame_from_grasp.position - gpu[i].grasp.frame_from_grasp.position).norm(),
                cpu[i].grasp.frame_from_grasp.orientation.angularDistance(
                    gpu[i].grasp.frame_from_grasp.orientation),
                std::abs(cpu[i].grasp.opening - gpu[i].grasp.opening));
  }
  std::printf("%d of %zu statuses agree (%d accepted on the CPU); GPU %.3f s, CPU serial %.3f s\n",
              agree, problems.size(), feasible, gpu_seconds, cpu_seconds);
  require(agree >= static_cast<int>(problems.size()) - 2);
}
