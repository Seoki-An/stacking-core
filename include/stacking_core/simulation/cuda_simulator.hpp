#pragma once
#include <array>
#include <optional>
#include <span>
#include <stacking_core/cuda/context.hpp>
#include <stacking_core/simulation/types.hpp>

namespace stacking_core {
// A phase operates on the previous phase's device-resident body state.
// Metrics and requested samples are downloaded at phase boundaries.
// Empty mobility overrides preserve incoming roles. Independent phases reset
// warm contacts and stopping metrics; motion resets only when requested.
// Optional single-body robustness stopping. Uses FP64 model inertia, the legacy
// R^T*w angular convention and strict physical-time comparisons. quiet_steps counts
// energy-quiet OR near-motion-limit steps; settled_steps counts energy only.
struct cuda_robustness_stopping_t {
  Scalar min_time = 0, max_time = 1;
};
// Peak displacement from the input scene, across monitored dynamic bodies.
struct cuda_excursion_stopping_t {
  Scalar limit = 0, rotation_weight = 0;
};
struct cuda_simulation_phase_t {
  Scalar dt = .01;
  // World-frame COM forces during the first external_force_steps of this phase.
  // The pulse does not reset contacts, motion or stopping histories.
  std::map<EntityId, Vector3> external_forces;
  std::size_t external_force_steps = 0;
  std::size_t steps = 1;
  std::map<EntityId, mobility_e> mobility;
  bool reset_motion = false;
  // Extend a prior phase with the same dt/roles/monitored bodies and quiet
  // energy threshold, preserving warm contacts, quiet count, elapsed step
  // count and motion integrals. Minimum settling time may change.
  bool continue_previous = false;
  // Optional stopping: disabled when quiet_steps is zero. Energy is
  // (m*|v|^2 + w' I_body w)/m; the speed integral accumulates sqrt(energy)*dt.
  std::vector<EntityId> monitored;
  // Optional absolute cap across continued phases; zero leaves it disabled.
  std::size_t max_total_steps = 0;
  std::size_t min_steps = 0, quiet_steps = 0;
  Scalar energy_threshold = 0, motion_limit = 0;
  // Zero returns only the final snapshot. Otherwise sample every N steps
  // and always at phase completion, including early termination.
  std::size_t sample_stride = 0;
  std::optional<cuda_robustness_stopping_t> robustness;
  std::optional<cuda_excursion_stopping_t> excursion;
  // Final structural phase only. Reject when even an entirely quiet remainder
  // cannot satisfy quiet_steps. Never use for bounded-rocking robustness.
  bool stop_if_quiet_impossible = false;
  // Absent records every body (legacy behavior); otherwise a nonempty unique
  // subset of scene entities. This affects histories only, never dynamics.
  // Sample snapshots contain only these entities; final snapshots stay full.
  std::optional<std::vector<EntityId>> sampled_entities;
};
struct cuda_simulation_problem_t {
  std::uint64_t request_id = 0;
  std::shared_ptr<SceneSnapshot const> scene;
  simulation_config_t config;
  std::vector<cuda_simulation_phase_t> phases;
};
enum class cuda_simulation_status_e {
  complete,
  quiet,
  motion_limit,
  capacity_overflow,
  geometry_failure,
  numerical_failure,
  invalid_job,
  excursion_limit,
  quiet_impossible
};
struct cuda_simulation_sample_storage_t;
struct cuda_simulation_sample_t {
  std::size_t phase = 0, step = 0;
  Scalar time = 0;
  // Shared owned numerical history; snapshots are constructed only on request.
  std::shared_ptr<cuda_simulation_sample_storage_t const> storage;
  std::size_t offset = 0;
  [[nodiscard]] std::shared_ptr<SceneSnapshot const> snapshot() const;
  [[nodiscard]] pose_t const &pose(EntityId id) const;
};
struct cuda_simulation_phase_result_t {
  cuda_simulation_status_e status = cuda_simulation_status_e::complete;
  std::size_t steps = 0, quiet_steps = 0;
  // Maxima across monitored bodies at the final step, not temporal peaks.
  Scalar max_energy = 0, max_motion_integral = 0;
  simulation_solver_stats_t solver;
  std::size_t unconverged_steps = 0;
  std::map<EntityId, Scalar> motion_integrals;
  std::size_t settled_steps = 0; // Energy-only count for robustness stopping.
};
struct cuda_simulation_geometry_failure_t {
  std::size_t phase = 0,
              step = 0; // Zero-based phase, one-based attempted step.
  collision_pair_t pair;
  bool direction_query = false; // False for analytical plane contacts.
  // Geometry fields only; implicit pose derivatives and linear_residual are
  // not evaluated by simulation and remain zero in this diagnostic record.
  cuda_query_result_t query;
  // Exact device poses for bit-preserving replay. Snapshot construction
  // normalizes quaternions in FP64 and may change the subsequent FP32 rounding.
  std::array<float, 7> pose_first{}, pose_second{};
  // State entering the failed timestep, for diagnosis; not a completed result.
  std::shared_ptr<SceneSnapshot const> snapshot;
};
struct cuda_simulation_result_t {
  cuda_job_t job;
  cuda_simulation_status_e status = cuda_simulation_status_e::invalid_job;
  std::shared_ptr<SceneSnapshot const> snapshot;
  std::vector<contact_t>
      contacts; // Features immediately before the final integration.
  std::vector<cuda_simulation_phase_result_t> phases;
  std::vector<cuda_simulation_sample_t> samples;
  std::optional<cuda_simulation_geometry_failure_t> geometry_failure;
  [[nodiscard]] Eigen::Matrix<Scalar, Eigen::Dynamic, 7, Eigen::RowMajor>
  sample_poses(EntityId id) const;
};
class CudaSimulator {
public:
  explicit CudaSimulator(cuda_capacity_t capacity, int device = 0);
  ~CudaSimulator();
  CudaSimulator(CudaSimulator const &) = delete;
  CudaSimulator &operator=(CudaSimulator const &) = delete;
  // Every call starts independent branches. Models are cached; evolving state
  // lives on device for this call and is returned as explicit snapshots.
  [[nodiscard]] std::vector<cuda_simulation_result_t>
  run(std::span<cuda_simulation_problem_t const> problems);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace stacking_core
