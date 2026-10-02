#pragma once
#include <array>
#include <stacking_core/cuda/context.hpp>
#include <stacking_core/simulation/types.hpp>

namespace stacking_core {
// Frozen 3D hard-contact problem. Generalized velocities use the caller's
// frame convention (simulation uses frame-linear and body-angular velocity).
struct cuda_constraint_node_t {
  Matrix6 mass = Matrix6::Identity(); // Effective M + dt D.
  Vector6 momentum = Vector6::Zero(); // Physical M v0 + dt force.
};
struct cuda_constraint_contact_t {
  std::uint32_t first = 0, second = UINT32_MAX;
  // Map generalized velocities to (tangent, tangent, normal), including dt.
  // UINT32_MAX means no second dynamic body. Known static/kinematic motion
  // must already be folded into error, as in the CPU simulation assembler.
  std::array<Matrix36, 2> jac = {Matrix36::Zero(), Matrix36::Zero()};
  Vector3 error = Vector3::Zero();
  double friction = 0.5;
};
struct cuda_constraint_state_t {
  // CPU SubADMM's scaled multiplier and y = beta * Jbar * v - lambda.
  std::array<float, 3> impulse = {};
  std::array<std::array<float, 3>, 2> auxiliary = {};
};
struct cuda_constraint_problem_t {
  std::uint64_t request_id = 0;
  std::vector<cuda_constraint_node_t> nodes;
  std::vector<cuda_constraint_contact_t> contacts;
  simulation_solver_config_t config;
  double dynamics_scale = 1;
  // Explicit, caller-owned warm state; never implicitly matched by batch slot.
  // Empty means zero contact state. Otherwise requires identical contact order,
  // dynamic-side order, frames and row scaling. Warm beta is clamped to config
  // bounds and auxiliaries are converted before the first projection.
  std::vector<cuda_constraint_state_t> warm_start;
  double warm_beta = 0;
};
enum class cuda_constraint_status_e : std::uint32_t {
  converged,
  iteration_limit,
  stagnated,
  numerical_failure,
  invalid_job
};
struct cuda_constraint_result_t {
  cuda_job_t job;
  cuda_constraint_status_e status = cuda_constraint_status_e::invalid_job;
  simulation_solver_stats_t solver;
  float beta = 0;
  int beta_updates = 0;
  std::vector<Vector6> velocities;
  // Unscaled contact multipliers S * lambda; dt is already in the Jacobian.
  std::vector<Vector3> impulses;
  std::vector<float> row_scales;
  std::vector<cuda_constraint_state_t> state;
};
// Optional stacking-core::simulation-cuda target. Synchronous, reusable frozen
// graph workspace, not a timestep/rollout simulator. Capacity overflow rejects
// a whole job; failures return no partial velocities or warm state.
class CudaConstraintSolver {
public:
  explicit CudaConstraintSolver(cuda_capacity_t capacity, int device = 0);
  ~CudaConstraintSolver();
  CudaConstraintSolver(CudaConstraintSolver const &) = delete;
  CudaConstraintSolver &operator=(CudaConstraintSolver const &) = delete;
  [[nodiscard]] std::size_t allocated_bytes() const;
  [[nodiscard]] std::vector<cuda_constraint_result_t>
  solve(std::span<cuda_constraint_problem_t const> problems);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace stacking_core
