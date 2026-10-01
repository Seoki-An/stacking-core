#pragma once
#include <array>
#include <stacking_core/cuda/context.hpp>
#include <stacking_core/posegen/types.hpp>

namespace stacking_core {
// Frozen graph inputs use indices into nodes. Jacobians map scene-frame wrenches
// to contact coordinates (tangent, tangent, normal), exactly as CPU ForceGraph.
struct cuda_force_node_t {
  double mass = 1;
  bool boundary = false;
};
struct cuda_force_contact_t {
  std::uint32_t first = 0;
  // UINT32_MAX denotes a ground contact with only the first incidence.
  std::uint32_t second = UINT32_MAX;
  std::array<Matrix36, 2> jac = {Matrix36::Zero(), Matrix36::Zero()};
  double gap = 0, friction = 0.5;
};
struct cuda_force_state_t {
  std::array<float, 3> representative = {};
  std::array<std::array<float, 3>, 2> force = {}, consensus_dual = {};
  std::array<std::array<float, 4>, 2> auxiliary = {}, contact_dual = {};
};
struct cuda_force_problem_t {
  std::uint64_t request_id = 0;
  std::uint32_t candidate = UINT32_MAX;
  std::vector<cuda_force_node_t> nodes;
  std::vector<cuda_force_contact_t> contacts;
  posegen_config_t config;
  // Empty means cold start. Otherwise exactly one state per contact, in the
  // SAME topology/order and contact frames. Callers own any contact matching.
  // Unscaled duals are retained; betas restart from config on every solve.
  std::vector<cuda_force_state_t> warm_start;
};
enum class cuda_force_status_e : std::uint32_t {
  converged,
  iteration_limit,
  numerical_failure,
  invalid_job
};
struct cuda_force_result_t {
  cuda_job_t job;
  cuda_force_status_e status = cuda_force_status_e::invalid_job;
  posegen_force_solver_stats_t solver;
  float beta_contact = 0, beta_consensus = 0;
  int beta_updates = 0, factorizations = 0;
  // Same force value terms as PoseObjective, including its omission of wrench
  // constants for isolated nodes. Cone violation concerns representative forces.
  float c_feq = 0, c_comp = 0, c_reg = 0, cone_violation = 0;
  std::vector<cuda_force_state_t> state;
  std::vector<float> contact_multipliers;
  std::vector<std::array<float, 6>> net_wrenches;
};
// Independent frozen-graph workspace; does not change PoseGenerator's backend.
// Uses only capacity.batch/bodies/contacts/incidences. All solves are synchronous;
// buffers are allocated once and reused. A failed job never returns partial state.
class CudaForceSolver {
public:
  explicit CudaForceSolver(cuda_capacity_t capacity, int device = 0);
  ~CudaForceSolver();
  CudaForceSolver(CudaForceSolver const &) = delete;
  CudaForceSolver &operator=(CudaForceSolver const &) = delete;
  [[nodiscard]] std::size_t allocated_bytes() const;
  [[nodiscard]] std::vector<cuda_force_result_t>
  solve(std::span<cuda_force_problem_t const> problems);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace stacking_core
