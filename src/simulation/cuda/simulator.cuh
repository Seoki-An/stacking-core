#pragma once
#include "../../cuda/queries.cuh"
#include "constraint.cuh"
namespace stacking_core::cuda_detail {
struct simulation_config_device_t {
  float dt, gravity[3], linear_damping, angular_damping, margin, beta_init, scale_reference;
  float patch_eps, patch_damping;
  int dim = 3;
  int projection_iters = 20;
  float projection_tol = 1e-5f, friction_ratio = .01f;
  constraint_config_t solver;
};
struct simulation_phase_device_t {
  simulation_config_device_t config;
  unsigned steps = 0, min_steps = 0, quiet_steps = 0, sample_stride = 0;
  float energy_threshold = 0, motion_limit = 0;
  int reset_motion = 0, enabled = 0, continue_previous = 0;
  int robustness = 0, excursion = 0, stop_if_quiet_impossible = 0;
  double excursion_limit = 0, rotation_weight = 0;
  double metric_dt = 0, min_time = 0, max_time = 0;
  double metric_energy_threshold = 0, metric_motion_limit = 0;
};
struct simulation_body_state_t {
  float error_reduction = .2f;
  float external_force[3] = {};
  unsigned external_force_steps = 0;
  int mobility = -1, monitored = 0, sample_slot = -1;
  double mass = 1, inertia[9] = {};
  double reference_pose[7] = {};
};
struct simulation_progress_t {
  // 0 running, 1 completed, 2 quiet, 3 motion limit, 4 capacity,
  // 5 geometry failure, 6 numerical failure, 7 unavailable,
  // 8 peak excursion limit, 9 quiet window impossible (valid partial states).
  int status = 0;
  int failed_pair = -1;
  unsigned steps = 0, elapsed_steps = 0, quiet_steps = 0, unconverged_steps = 0,
           samples = 0;
  float energy = 0, motion_integral = 0;
  double robustness_energy = 0, robustness_integral = 0;
  unsigned settled_steps = 0;
};
// Warm impulse and auxiliaries as scene-frame wrenches (force, moment), so
// they keep their physical meaning when contact rows turn between steps. Rows
// are re-expressed as basis' * wrench, as the CPU solver does.
struct simulation_warm_t {
  int valid = 0;
  float impulse[6] = {}, auxiliary[2][6] = {};
};
struct simulation_feature_t {
  // Stable potential-pair slot maps geometry identities across timesteps.
  int active = 0, contact = -1;
  float torsion = 0, gap = 0, normal[3] = {}, first[3] = {}, second[3] = {},
        friction = 0;
  // Patch semi-axes and first principal axis (scene frame) for 6D contacts.
  float semi_axis[2] = {}, axis[3] = {};
};
// Per-instance world geometry, refreshed by dynamics before pair detection.
struct simulation_geometry_t {
  cuda_pose_t pose;
  cuda_bounds_t bounds;
};
struct simulation_view_t {
  scene_data_t scene;
  cuda_body_t *bodies;
  constraint_view_t constraints;
  simulation_phase_device_t const *phases;
  simulation_body_state_t *body_state;
  simulation_progress_t *progress;
  float *motion_integrals;
  cuda_query_t *queries;
  contact_query_result_t *query_results;
  unsigned *query_active;
  query_queue_t query_queue;
  simulation_feature_t *features;
  simulation_warm_t *warm;
  unsigned const *pair_counts;
  cuda_body_t *samples;
  unsigned *sample_steps;
  std::size_t pair_capacity, sample_capacity, contact_capacity;
  std::size_t sample_body_capacity = 0;
  simulation_geometry_t *geometry = nullptr;
  // Screened pair slots, compacted so warps evaluate only those.
  unsigned *pair_list = nullptr, *pair_list_count = nullptr;
};
void simulation_begin(simulation_view_t v, cudaStream_t stream);
void simulation_prepare(simulation_view_t v, cudaStream_t stream);
void simulation_assemble(simulation_view_t v, cudaStream_t stream);
void simulation_integrate(simulation_view_t v, cudaStream_t stream);
} // namespace stacking_core::cuda_detail
