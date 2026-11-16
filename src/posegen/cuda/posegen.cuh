#pragma once
#include "../../cuda/queries.cuh"
#include "force.cuh"
namespace stacking_core::cuda_detail {
// A robust scene (k_robust > 0) solves four more force problems that push the
// candidate sideways along +x, -x, +y and -y. Case s of scene j uses force slot
// s * batch + j and shares the nominal slot's contact graph. A case waits
// (force status 5) until the nominal solution it starts from is solved.
constexpr int robust_cases = 4;
struct pose_config_t {
  force_config_t force;
  float beta_contact = 1, beta_consensus = 1;
  float eps_gap = 0, eps_comp = 0, eps_target = 0, k_gap = 0, k_gap_c = 0;
  float k_target = 0, k_potential = 0, k_xy = 0, k_box = 0, k_reg = 0,
        k_lower = 0;
  bool has_box_bounds = false;
  float box_bounds[4] = {};
  float w_box = 1, ground_height = 0, scene_tol = 0, candidate_tol = 0;
  float k_robust = 0, robust_load = 0;
  float tr_eps = .1f, tr_tol = 1e-8f, delta_init = .125f, delta_max = 1;
  float delta_reduce = .25f, delta_expand = 2, lower = .25f, upper = .75f,
        improvement = .125f;
  int max_iters = 100;
};
struct pose_eval_t {
  float value = 0, grad[6] = {}, hess[36] = {}, c_gap = 0, c_feq_robust = 0;
  force_job_t force;
};
struct pose_job_t {
  pose_config_t config;
  // 0 active; 1 converged; 2 iteration cap; 3 geometry failure; 4 numerical
  // failure; 5 capacity failure; 6 unsupported; 7 pose precision limit. Finite
  // accepted data may survive a failure.
  int failed_query = -1, geometry_rejections = 0, rejected_geometry_eval = 0;
  int status = 0, candidate = 0, valid = 0, iters = 0, evals = 0, accepted = 0;
  int scene_pairs = 0, candidate_pairs = 0, contacts = 0, old_contacts = 0;
  int rebuilds = 0, reuses = 0, step_boundary = 0;
  // A force solve may span rounds while other scenes keep stepping. phase is
  // set from the round an evaluation starts until its force solve stops;
  // started marks this round's start and ready this round's objective/step.
  int phase = 0, started = 0, ready = 0;
  float delta = 0, step[6] = {}, approximate_hess[36] = {};
  cuda_pose_t initial, accepted_pose;
  pose_eval_t current, trial;
};
struct pose_body_t {
  float mass = 0;
  // scene_component keeps the first evaluation's scene-pair components;
  // scene pairs are queried once, so later evaluations reuse them.
  int component = 0, reachable = 0, scene_component = 0;
};
struct pose_contact_t {
  int first = 0, second = -1, geometry_first = 0, geometry_second = -1,
      query = 0;
  float point[2][3] = {}, normal[3] = {}, gap = 0, rotation[9] = {};
};
struct pose_warm_t {
  pose_contact_t contact;
  float representative[3] = {};
  force_incidence_t incidence[2];
};
struct pose_contribution_t {
  float value = 0, gap = 0, grad[6] = {}, hess[36] = {};
};
struct pose_output_contact_t {
  int first = 0, second = -1;
  float gap = 0, point[2][3] = {}, normal[3] = {}, force[2][3] = {};
};
struct pose_view_t {
  scene_data_t scene;
  cuda_body_t *scene_bodies;
  pose_job_t *jobs;
  pose_body_t *bodies;
  cuda_query_t *queries;
  cuda_query_result_t *features;
  query_queue_t queue;
  force_view_t force;
  pose_contact_t *contacts;
  pose_warm_t *warm;
  int *warm_lookup;
  pose_contribution_t *contributions;
  pose_output_contact_t *accepted_contacts;
  float *accepted_wrenches;
  int *accepted_counts;
  std::size_t query_capacity, pair_capacity;
  // Force slots per scene: 1, or 1 + robust_cases when any scene is robust.
  int cases = 1;
  // Evaluations per scene, as many as lockstep outer iterations allowed.
  int max_evals = 1;
};
void pose_queries(pose_view_t view, cudaStream_t stream);
void pose_graph(pose_view_t view, cudaStream_t stream);
void pose_robust_start(pose_view_t view, cudaStream_t stream);
void pose_force_stage(pose_view_t view, cudaStream_t stream);
void pose_objective(pose_view_t view, cudaStream_t stream);
void pose_accept(pose_view_t view, cudaStream_t stream);
void pose_step(pose_view_t view, cudaStream_t stream);
void pose_progress(pose_view_t view, unsigned *flags, cudaStream_t stream);
} // namespace stacking_core::cuda_detail
