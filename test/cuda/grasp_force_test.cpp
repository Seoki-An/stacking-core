#include "../../src/planner/grasp/force.hpp"

#include <stacking_core/planner/cuda_grasp_force.hpp>

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <source_location>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

  using namespace stacking_core;

  void require(
    bool condition,
    std::source_location location = std::source_location::current()) {
    if (!condition) {
      throw std::runtime_error(
        "grasp force test requirement failed at line " +
        std::to_string(location.line()));
    }
  }

  // Contacts on a sphere around the center, pushing roughly inward.
  cuda_grasp_force_problem_t make_problem(std::mt19937& random, int count) {
    std::uniform_real_distribution<Scalar> unit(-1.0, 1.0);
    std::uniform_real_distribution<Scalar> gap(-0.01, 0.03);
    cuda_grasp_force_problem_t problem;
    problem.center = Vector3 {0.5, 0.2, 1.0};
    for (int i = 0; i < count; ++i) {
      Vector3 const offset =
        Vector3 {unit(random), unit(random), unit(random)}.normalized();
      Vector3 const normal =
        (-offset + 0.3 * Vector3 {unit(random), unit(random), unit(random)})
          .normalized();
      problem.contacts.push_back(cuda_grasp_force_contact_t {
        .point = problem.center + 0.3 * offset,
        .normal = normal,
        .gap = gap(random),
      });
    }
    return problem;
  }

  // FP64 reference: the same ADMM at a tight tolerance. Forces wrench-major.
  std::vector<Vector3> reference(
    cuda_grasp_force_problem_t const& problem, grasp_force_config_t config) {
    config.admm.tol_abs = 1e-11;
    config.admm.tol_rel = 1e-12;
    config.admm.max_iters = 200000;
    std::vector<Matrix36> jacobians;
    std::vector<Scalar> diags;
    for (cuda_grasp_force_contact_t const& contact : problem.contacts) {
      jacobians.push_back(grasp_detail::contact_jacobian(
        contact.point, contact.normal, problem.center));
      diags.push_back(
        config.rho + config.weight.complementarity * contact.gap * contact.gap);
    }
    std::vector<Vector3> out;
    for (Vector6 const& wrench :
         grasp_detail::disturbance_wrenches(config.wrench_scale)) {
      grasp_detail::admm_forces_t const solved =
        grasp_detail::solve_admm_forces(jacobians, diags, wrench, config);
      require(solved.converged);
      out.insert(out.end(), solved.forces.begin(), solved.forces.end());
    }
    return out;
  }

}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::puts("no CUDA device; skipping grasp force test");
    return 77;
  }

  grasp_force_config_t config;
  config.solver = grasp_force_solver_e::cone_admm;
  config.friction = 1.0;
  config.weight.wrench = 0.1;
  config.weight.complementarity = 10.0;
  config.weight.moment = 10.0;
  config.admm.tol_abs = 1e-5;
  config.admm.tol_rel = 1e-6;
  config.admm.max_iters = 20000;

  std::mt19937 random {7};
  std::vector<cuda_grasp_force_problem_t> problems;
  for (int count : {1, 2, 4, 8, 11, 32}) {
    for (int repeat = 0; repeat < 3; ++repeat) {
      problems.push_back(make_problem(random, count));
    }
  }
  problems.push_back(cuda_grasp_force_problem_t {});  // No contacts at all.

  CudaGraspForceSolver solver;
  std::vector<cuda_grasp_force_result_t> const results =
    solver.solve(problems, config);
  require(results.size() == problems.size());
  for (std::size_t p = 0; p < problems.size(); ++p) {
    cuda_grasp_force_problem_t const& problem = problems[p];
    cuda_grasp_force_result_t const& result = results[p];
    std::size_t const count = problem.contacts.size();
    require(result.converged);
    require(result.forces.size() == cuda_grasp_force_wrenches * count);
    require(result.state.size() == result.forces.size());
    require(std::isfinite(result.value));
    if (count == 0) {
      continue;
    }
    std::vector<Vector3> const expected = reference(problem, config);
    Scalar scale = 1.0;
    for (Vector3 const& force : expected) {
      scale = std::max(scale, force.cwiseAbs().maxCoeff());
    }
    for (std::size_t k = 0; k < expected.size(); ++k) {
      Matrix3 const frame =
        grasp_detail::contact_frame(problem.contacts[k % count].normal);
      Vector3 const force = frame.transpose() * result.forces[k];
      require((force - expected[k]).cwiseAbs().maxCoeff() < 2e-3 * scale);
      // Forces come from the projected lifted point [t1, t2, e, n], which is
      // cone-feasible; its lift coordinate e converges to eps.
      Scalar const lift = result.state[k][2];
      Scalar const tangent = std::sqrt(force.head<2>().squaredNorm() + lift * lift);
      require(
        tangent <= config.friction * force[2] * (1.0 + 1e-5) + 1e-7);
      require(std::abs(lift - config.eps) < 1e-4);
    }
  }

  // A warm start from the previous state reaches the same solution of a
  // slightly changed problem in fewer iterations than a cold start.
  std::vector<cuda_grasp_force_problem_t> moved;
  for (std::size_t p = 0; p < problems.size(); ++p) {
    cuda_grasp_force_problem_t problem = problems[p];
    for (cuda_grasp_force_contact_t& contact : problem.contacts) {
      contact.point += Vector3 {1e-3, -5e-4, 2e-4};
      contact.gap += 1e-3;
    }
    moved.push_back(problem);
  }
  std::vector<cuda_grasp_force_result_t> const cold =
    solver.solve(moved, config);
  for (std::size_t p = 0; p < moved.size(); ++p) {
    moved[p].warm_start = results[p].state;
  }
  std::vector<cuda_grasp_force_result_t> const warm =
    solver.solve(moved, config);
  int cold_iters = 0;
  int warm_iters = 0;
  for (std::size_t p = 0; p < moved.size(); ++p) {
    require(cold[p].converged && warm[p].converged);
    cold_iters += cold[p].iters;
    warm_iters += warm[p].iters;
    Scalar scale = 1.0;
    for (Vector3 const& force : cold[p].forces) {
      scale = std::max(scale, force.cwiseAbs().maxCoeff());
    }
    for (std::size_t k = 0; k < cold[p].forces.size(); ++k) {
      require(
        (warm[p].forces[k] - cold[p].forces[k]).cwiseAbs().maxCoeff() <
        4e-3 * scale);
    }
  }
  require(warm_iters < cold_iters);
  std::printf(
    "grasp force: %zu problems, cold %d iterations, warm %d iterations\n",
    moved.size(), cold_iters, warm_iters);

  grasp_force_config_t newton = config;
  newton.solver = grasp_force_solver_e::penalty_newton;
  bool rejected_newton = false;
  try {
    static_cast<void>(solver.solve(problems, newton));
  } catch (std::invalid_argument const&) {
    rejected_newton = true;
  }
  require(rejected_newton);

  cuda_grasp_force_problem_t too_many = make_problem(random, 33);
  bool rejected = false;
  try {
    static_cast<void>(solver.solve({&too_many, 1}, config));
  } catch (std::invalid_argument const&) {
    rejected = true;
  }
  require(rejected);
}
