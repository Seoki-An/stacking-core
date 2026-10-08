#pragma once

#include <stacking_core/planner/grasp.hpp>

#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace stacking_core {

  // The cone_admm grasp force subproblem (see grasp_force_solver_e), solved
  // in FP32 on the GPU for the five disturbance wrenches of the CPU
  // refinement. The iteration matches grasp_detail::solve_admm_forces, which
  // is its FP64 reference; warm starts are available only here. Other force
  // solvers are rejected.

  struct cuda_grasp_force_contact_t {
    // Contact point on the target, and the direction in which the hand
    // pushes the target.
    Vector3 point = Vector3::Zero();
    Vector3 normal = Vector3::UnitZ();
    Scalar gap = 0.0;
  };

  // ADMM state of one contact for one wrench: the lifted cone auxiliary
  // [t1, t2, eps, n] followed by its unscaled dual.
  using cuda_grasp_force_state_t = std::array<float, 8>;

  inline constexpr std::size_t cuda_grasp_force_wrenches = 5;
  inline constexpr std::size_t cuda_grasp_force_max_contacts = 32;

  struct cuda_grasp_force_problem_t {
    // Wrench reference point, usually the target position.
    Vector3 center = Vector3::Zero();
    std::vector<cuda_grasp_force_contact_t> contacts;
    // Empty is a cold start. Otherwise one state per wrench
    // and contact, wrench-major, from a previous result for the same contacts.
    std::vector<cuda_grasp_force_state_t> warm_start;
  };

  struct cuda_grasp_force_result_t {
    // World-frame forces, wrench-major.
    std::vector<Vector3> forces;
    std::vector<cuda_grasp_force_state_t> state;
    // The cone_admm objective summed over wrenches, including the rho term,
    // evaluated in FP64 at the returned forces.
    Scalar value = 0.0;
    // Largest iteration count over the wrenches, and whether all met their
    // stopping test.
    int iters = 0;
    bool converged = false;
  };

  // Solves a batch of independent problems with one warp per problem and
  // wrench. Buffers grow on demand and are reused; solve() is synchronous.
  class CudaGraspForceSolver {
  public:
    explicit CudaGraspForceSolver(int device = 0);
    ~CudaGraspForceSolver();
    CudaGraspForceSolver(CudaGraspForceSolver const&) = delete;
    CudaGraspForceSolver& operator=(CudaGraspForceSolver const&) = delete;

    [[nodiscard]] std::vector<cuda_grasp_force_result_t> solve(
      std::span<cuda_grasp_force_problem_t const> problems,
      grasp_force_config_t const& config);

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
  };

}  // namespace stacking_core
