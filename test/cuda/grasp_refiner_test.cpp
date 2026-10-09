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
    throw std::runtime_error("grasp refiner test requirement failed at line " +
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

} // namespace

int main() {
  if (cuda_devices().empty()) {
    std::puts("no CUDA device; skipping grasp refiner test");
    return 77;
  }
  grasp_problem_t const problem = grasp_fixture::problem();
  grasp_generation_config_t config;
  // The tabletop margins of the grasp corpus.
  config.separate_margin = 0.003;
  config.plane_separate_margin = 0.002;
  config.contact_margin = 0.003;
  config.trust_region.max_iters = 100;
  config.alm.max_iters = 20;
  config.force.enabled = true;
  config.force.solver = grasp_force_solver_e::cone_admm;

  std::mt19937 random{9};
  std::uniform_real_distribution<Scalar> unit(-1.0, 1.0);
  auto random_grasp = [&] {
    return grasp_t{
        .frame_from_grasp = grasp_fixture::rotated(
            {0.02 * unit(random), 0.02 * unit(random), 0.02 * unit(random)},
            0.4 * unit(random), {unit(random), unit(random), unit(random)}),
        .opening = 0.02 * unit(random),
    };
  };
  CudaGraspRefiner refiner;

  // One device evaluation against the CPU at the seed culling margin.
  std::vector<grasp_t> grasps;
  for (int i = 0; i < 32; ++i)
    grasps.push_back(random_grasp());
  std::vector<cuda_detail::grasp_device_evaluation_t> const device =
      cuda_grasp_refiner_access_t::evaluate(refiner, problem, grasps, config);
  grasp_detail::grasp_layout_t const layout = grasp_detail::make_grasp_layout(problem);
  max_error_t objective{"objective"}, gradient{"gradient"}, score{"score"},
      row_value{"row value"}, row_jac{"row Jacobian"};
  int culled_once = 0;
  for (std::size_t i = 0; i < grasps.size(); ++i) {
    grasp_detail::grasp_evaluation_t const cpu =
        grasp_detail::evaluate_grasp(problem, config, grasps[i], layout, 1e-9);
    require(cpu.finite());
    cuda_detail::grasp_device_evaluation_t const& gpu = device[i];
    require(gpu.rows.size() == 8 * static_cast<std::size_t>(cpu.c_ineq.size()));
    objective.add(gpu.value[0], cpu.objective, 1e-5);
    score.add(gpu.value[1], cpu.score, 1e-5);
    for (int k = 0; k < 7; ++k)
      gradient.add(gpu.value[2 + k], cpu.grad(k), 1e-3);
    for (Eigen::Index r = 0; r < cpu.c_ineq.size(); ++r) {
      float const* row = gpu.rows.data() + 8 * r;
      bool const gpu_culled = r < cpu.obstacle_rows && row[0] == -1e-9f &&
                              std::all_of(row + 1, row + 8, [](float v) { return v == 0.f; });
      bool const cpu_culled = r < cpu.obstacle_rows && cpu.c_ineq(r) == -1e-9 &&
                              cpu.jac_ineq.row(r).isZero(0.0);
      if (gpu_culled != cpu_culled) {
        // FP32 and FP64 bounds may disagree only on a row that is inactive.
        ++culled_once;
        require((gpu_culled ? cpu.c_ineq(r) : Scalar{row[0]}) < 0.0);
        continue;
      }
      row_value.add(row[0], cpu.c_ineq(r), 1e-6);
      for (int k = 0; k < 7; ++k)
        row_jac.add(row[1 + k], cpu.jac_ineq(r, k), 1e-5);
    }
  }
  std::printf("evaluation: %zu grasps, %d rows culled on one side only; max scaled errors: "
              "objective %.2e, gradient %.2e, score %.2e, rows %.2e, row Jacobians %.2e\n",
              grasps.size(), culled_once, objective.max, gradient.max, score.max,
              row_value.max, row_jac.max);

  // Lockstep solves against solve_grasp_pose from the same seeds.
  std::vector<grasp_t> seeds;
  for (int i = 0; i < 8; ++i)
    seeds.push_back(random_grasp());
  cuda_grasp_refinement_item_t const item{
      .problem = {.phases = problem.phases, .gripper = problem.gripper}, .seeds = seeds};
  cuda_grasp_refinement_profile_t profile;
  std::vector<grasp_result_t> const results =
      refiner.refine(std::span{&item, 1}, config, &profile).front();
  require(results.size() == seeds.size());
  int agree = 0;
  for (std::size_t i = 0; i < seeds.size(); ++i) {
    grasp_problem_t seeded = problem;
    seeded.seed = seeds[i];
    grasp_result_t const cpu = solve_grasp_pose(seeded, config);
    grasp_result_t const& gpu = results[i];
    require(gpu.candidates.size() == 1);
    grasp_candidate_t const& a = cpu.candidates.front();
    grasp_candidate_t const& b = gpu.candidates.front();
    agree += cpu.status == gpu.status;
    std::printf("seed %zu: CPU %s score %.4f in %d iterations; GPU %s score %.4f in %d "
                "iterations; grasp distance %.2e m, %.2e rad\n",
                i, cpu.status == solve_status_e::success ? "feasible" : "infeasible", a.score,
                a.solver.iters, gpu.status == solve_status_e::success ? "feasible" : "infeasible",
                b.score, b.solver.iters,
                (a.grasp.frame_from_grasp.position - b.grasp.frame_from_grasp.position).norm(),
                a.grasp.frame_from_grasp.orientation.angularDistance(
                    b.grasp.frame_from_grasp.orientation));
  }
  std::printf("%d of %zu statuses agree; %d rounds, setup %.3f s, device %.3f s, "
              "validation %.3f s\n",
              agree, seeds.size(), profile.rounds, profile.setup_seconds,
              profile.device_seconds, profile.validation_seconds);
  require(agree == static_cast<int>(seeds.size()));

  // Lanes are independent: a batch of different problems, here the fixture
  // and its first phase alone, reproduces each problem's own refinement.
  std::vector<cuda_grasp_refinement_item_t> items{
      item, {.problem = {.phases = {problem.phases.front()}, .gripper = problem.gripper},
             .seeds = {seeds.begin(), seeds.begin() + 5}}};
  std::vector<std::vector<grasp_result_t>> const together = refiner.refine(items, config);
  require(together.size() == 2);
  for (std::size_t i = 0; i < items.size(); ++i) {
    std::vector<grasp_result_t> const alone = refiner.refine(std::span{&items[i], 1}, config).front();
    require(together[i].size() == alone.size());
    for (std::size_t s = 0; s < alone.size(); ++s) {
      grasp_candidate_t const& a = alone[s].candidates.front();
      grasp_candidate_t const& b = together[i][s].candidates.front();
      require(a.grasp.frame_from_grasp.position == b.grasp.frame_from_grasp.position);
      require(a.grasp.frame_from_grasp.orientation.coeffs() ==
              b.grasp.frame_from_grasp.orientation.coeffs());
      require(a.grasp.opening == b.grasp.opening && a.score == b.score &&
              a.solver.iters == b.solver.iters && alone[s].status == together[i][s].status);
    }
  }
  std::puts("a batch of two problems reproduces each problem's refinement bitwise");
}
