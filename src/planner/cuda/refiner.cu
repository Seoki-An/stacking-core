#include "../../cuda/bounds.cuh"
#include "cull.cuh"
#include "../../cuda/runtime.hpp"
#include "assembly.cuh"
#include "joint_lane.cuh"
#include "lane.cuh"
#include "refiner.hpp"

namespace stacking_core::cuda_detail {
namespace {
constexpr unsigned full = 0xffffffffu;
constexpr int max_contacts = grasp_max_target_slots;

struct round_view_t {
  scene_data_t scene;
  cuda_body_t* scene_bodies;
  grasp_lanes_t lanes;
  grasp_solve_params_t solve;
  grasp_problem_layout_t const* problems;
  grasp_hand_t const* hand_models;
  grasp_assembly_t const* assemblies;
  // Each lane's problem and first job, and each job's lane.
  int const* lane_problem;
  int const* lane_job;
  int const* job_lane;
  int jobs;
  cuda_pose_t const* phase_from_ref;
  int const* hand_view;
  cuda_query_t const* queries;
  float const* query_margin;
  int const* query_counts;
  cuda_query_result_t* results;
  query_queue_t queue;
  unsigned char* culled;
  grasp_obstacle_row_t const* rows;
  // Culling tables: each phase's hand geometry keys, each query's key, the
  // per-job hand bounds of the round, and each job query's static second
  // bounds.
  int hand_key_capacity;
  int const* hand_key_counts;
  int const* hand_keys;
  int const* query_hand;
  bounds_t* hand_bounds;
  bounds_t* second_bounds;
  // Per job, the closed then the open hand bodies, hand_stride slots each.
  grasp_hand_body_t* hands;
  int hand_stride;
  // Per lane, max_contacts force contacts and 5 * max_contacts state rows.
  grasp_force_feature_t* features;
  grasp_force_contact_t* contacts;
  grasp_force_job_t* force_jobs;
  float* force_state;
  int* force_counts;
  int* active;
};

__device__ int warp_index() {
  return (blockIdx.x * blockDim.x + threadIdx.x) / 32;
}

__device__ int thread_index() {
  return blockIdx.x * blockDim.x + threadIdx.x;
}

__global__ void init_kernel(round_view_t v, cuda_pose_t const* poses, float const* openings) {
  int const l = thread_index();
  if (l >= v.lanes.count)
    return;
  grasp_problem_layout_t const& problem = v.problems[v.lane_problem[l]];
  grasp_lane_state_t lane;
  lane.row_count = problem.row_count;
  lane.obstacle_rows = problem.obstacle_rows;
  lane.frame_from_grasp = lane.trial_frame_from_grasp = poses[l];
  lane.opening = lane.trial_opening = openings[l];
  // The seed evaluation fills buffer 0; start makes it the accepted one.
  lane.accepted = 1;
  lane.cull_margin = 1e-9f;
  v.lanes.lanes[l] = lane;
  v.force_counts[l] = -1;
}

// The closed and open hands of each lane's trial in every phase, with
// Jacobians in the first phase's grasp variables; poses go to the scene.
__global__ void kinematics_kernel(round_view_t v) {
  int const job = thread_index();
  if (job >= v.jobs)
    return;
  int const l = v.job_lane[job];
  grasp_lane_state_t const& lane = v.lanes.lanes[l];
  if (lane.done)
    return;
  int const k = v.lane_problem[l];
  grasp_problem_layout_t const& problem = v.problems[k];
  grasp_hand_t const& model = v.hand_models[k];
  int const phase = problem.phase_offset + job - v.lane_job[l];
  int const S = v.hand_stride, B = problem.hand_bodies;
  grasp_hand_body_t* hand = v.hands + static_cast<long>(job) * 2 * S;
  cuda_pose_t const local = compose(v.phase_from_ref[phase], lane.trial_frame_from_grasp);
  hand_kinematics(model, local, lane.trial_opening, true, hand);
  hand_kinematics(model, local, model.opening_upper, false, hand + S);
  matrix_t const R = rotation(v.phase_from_ref[phase]);
  for (int i = 0; i < 2 * B; ++i) {
    int const slot = i < B ? i : S + i - B;
    mat_t<6, 7>& J = hand[slot].jac;
    for (int r = 0; r < 6; ++r) {
      float const row[3] = {J(r, 0), J(r, 1), J(r, 2)};
      for (int c = 0; c < 3; ++c)
        J(r, c) = row[0] * R(0, c) + row[1] * R(1, c) + row[2] * R(2, c);
    }
    int const view = v.hand_view[phase * 2 * S + slot];
    if (view >= 0)
      v.scene_bodies[static_cast<long>(job) * v.scene.body_capacity + view].frame_from_body =
          hand[slot].frame_from_body;
  }
}

// One warp per job: marks culled obstacle queries and queues the rest in
// query order, ground queries as supports and pairs as contacts.
__global__ void cull_kernel(round_view_t v) {
  int const job = warp_index();
  if (job >= v.jobs)
    return;
  int const l = v.job_lane[job];
  grasp_problem_layout_t const& problem = v.problems[v.lane_problem[l]];
  int const p = job - v.lane_job[l], phase = problem.phase_offset + p;
  unsigned const lane_id = threadIdx.x & 31;
  long const base = static_cast<long>(job) * v.queue.capacity;
  grasp_lane_state_t const& lane = v.lanes.lanes[l];
  unsigned supports = 0, contacts = 0;
  if (!lane.done) {
    // The round's bounds of each hand geometry of this job.
    cuda_body_t const* bodies = v.scene_bodies + static_cast<long>(job) * v.scene.body_capacity;
    bounds_t* hand = v.hand_bounds + static_cast<long>(job) * v.hand_key_capacity;
    int const* keys = v.hand_keys + 2L * phase * v.hand_key_capacity;
    for (int k = lane_id; k < v.hand_key_counts[phase]; k += 32)
      hand[k] = query_geometry_bounds(v.scene, bodies[keys[2 * k]], keys[2 * k + 1]);
    __syncwarp();
    int const count = v.query_counts[phase];
    for (int start = 0; start < count; start += 32) {
      int const q = start + lane_id;
      bool evaluate = false, support = false;
      if (q < count) {
        cuda_query_t const& query = v.queries[base + q];
        support = query.kind == cuda_query_kind_e::ground;
        bool const target = p == 0 && q >= problem.target_query;
        evaluate = target ||
                   bounds_may_reach(hand[v.query_hand[static_cast<long>(phase) * v.queue.capacity + q]],
                                    v.second_bounds[base + q], query,
                                    v.query_margin[static_cast<long>(phase) * v.queue.capacity + q] +
                                        lane.cull_margin);
        v.culled[base + q] = !evaluate;
      }
      unsigned const support_mask = __ballot_sync(full, evaluate && support);
      unsigned const contact_mask = __ballot_sync(full, evaluate && !support);
      unsigned const below = (1u << lane_id) - 1u;
      if (evaluate && support)
        v.queue.indices[base + supports + __popc(support_mask & below)] = q;
      if (evaluate && !support)
        v.queue.indices[base + v.queue.contact_offset + contacts +
                        __popc(contact_mask & below)] = q;
      supports += __popc(support_mask);
      contacts += __popc(contact_mask);
    }
  }
  if (lane_id == 0) {
    v.queue.counts[3 * job] = supports;
    v.queue.counts[3 * job + 1] = contacts;
    v.queue.counts[3 * job + 2] = 0;
  }
}

// One warp per lane: the trial's obstacle rows, then on warp lane 0 the
// target terms, rows and force contacts; finally the force jobs.
__global__ void assemble_kernel(round_view_t v) {
  int const l = warp_index();
  if (l >= v.lanes.count)
    return;
  unsigned const lane_id = threadIdx.x & 31;
  grasp_lane_state_t const& lane = v.lanes.lanes[l];
  grasp_force_job_t* jobs = v.force_jobs + 5 * l;
  if (lane.done) {
    if (lane_id < 5)
      jobs[lane_id].count = 0;
    return;
  }
  int const k = v.lane_problem[l];
  grasp_problem_layout_t const& problem = v.problems[k];
  int const b = 1 - lane.accepted;
  grasp_row_t* rows = v.lanes.rows + static_cast<long>(2 * l + b) * v.solve.row_stride;
  grasp_value_t& value = v.lanes.values[2 * l + b];
  long const lane_job = v.lane_job[l];
  int const S = v.hand_stride;
  for (int r = lane_id; r < problem.obstacle_rows; r += 32) {
    grasp_obstacle_row_t const& row = v.rows[problem.row_offset + r];
    long const index = (lane_job + row.phase) * v.queue.capacity + row.query;
    if (v.culled[index]) {
      rows[r] = {-lane.cull_margin, {}};
      continue;
    }
    cuda_query_result_t const& result = v.results[index];
    if (result.status != cuda_query_status_e::success) {
      rows[r] = {NAN, {}};
      continue;
    }
    rows[r] = clearance_row(row.margin, result,
                            v.hands[(lane_job + row.phase) * 2 * S + row.hand].jac);
  }

  grasp_assembly_t const& a = v.assemblies[k];
  grasp_force_feature_t* features = v.features + l * max_contacts;
  int count = 0;
  if (lane_id == 0) {
    cuda_query_result_t const* pairs =
        v.results + lane_job * v.queue.capacity + problem.target_query;
    bool ok = true;
    for (int i = 0; i < a.pair_count; ++i)
      ok = ok && pairs[i].status == cuda_query_status_e::success;
    grasp_terms_t const terms =
        assemble_grasp(a, lane.trial_frame_from_grasp, lane.trial_opening,
                       v.hands + lane_job * 2 * S, pairs, rows + problem.obstacle_rows, features);
    value = {ok ? terms.objective : NAN, terms.score, terms.grad};
    count = a.force_enabled ? terms.force_count : 0;
  }
  count = __shfl_sync(full, count, 0);
  __syncwarp();
  // A different contact set starts the force solve cold.
  float* state = v.force_state + static_cast<long>(l) * 5 * max_contacts * 8;
  if (count != v.force_counts[l]) {
    for (int i = lane_id; i < 5 * max_contacts * 8; i += 32)
      state[i] = 0.f;
  }
  __syncwarp();
  if (lane_id == 0)
    v.force_counts[l] = count;
  if (lane_id < count)
    v.contacts[l * max_contacts + lane_id] = grasp_force_contact(a, features[lane_id]);
  if (lane_id < 5) {
    grasp_force_job_t& job = jobs[lane_id];
    job.contact_offset = l * max_contacts;
    job.count = count;
    job.state_offset = l * 5 * max_contacts + lane_id * count;
    for (int c = 0; c < 6; ++c)
      job.load[c] = a.wrench[lane_id][c];
  }
}

__global__ void envelope_kernel(round_view_t v) {
  int const l = thread_index();
  if (l >= v.lanes.count)
    return;
  grasp_lane_state_t const& lane = v.lanes.lanes[l];
  int const count = v.force_counts[l];
  if (lane.done || count <= 0)
    return;
  grasp_value_t& value = v.lanes.values[2 * l + 1 - lane.accepted];
  value.objective += grasp_force_envelope(
      v.assemblies[v.lane_problem[l]], v.features + l * max_contacts, count,
      v.force_state + static_cast<long>(l) * 5 * max_contacts * 8, value.grad);
}

// The static bounds of each job query's second geometry: only the hand
// moves within a batch.
__global__ void second_bounds_kernel(round_view_t v) {
  long const index = thread_index();
  if (index >= static_cast<long>(v.jobs) * v.queue.capacity)
    return;
  cuda_query_t const& query = v.queries[index];
  bounds_t out{};
  if (query.kind == cuda_query_kind_e::contact)
    out = query_geometry_bounds(
        v.scene, v.scene_bodies[static_cast<long>(query.job) * v.scene.body_capacity + query.second],
        query.geometry_second);
  v.second_bounds[index] = out;
}

__global__ void count_kernel(round_view_t v) {
  int const l = thread_index();
  if (l < v.lanes.count && !v.lanes.lanes[l].done)
    atomicAdd(v.active, 1);
}

// One simulation lane: its grasp, velocity, the velocity entering the last
// step, and its step.
struct simulation_lane_t {
  cuda_pose_t grasp;
  float opening = 0;
  float velocity[7] = {}, velocity_last[7] = {};
  int step = 0, overflow = 0;
};

// A contact of one simulation step: dt-scaled rows [normal; tangent 0;
// tangent 1] in the grasp variables, the right-hand side, the impulse and
// the inverse diagonal of the Delassus matrix.
struct simulation_contact_t {
  float J[3][7];
  float g[3], impulse[3], diag_inv[3];
};

struct simulation_view_t {
  grasp_simulation_entry_t const* entries;
  simulation_problem_t const* problems;
  simulation_lane_t* lanes;
  simulation_contact_t* contacts;
  float* trajectory;
  simulation_params_t params;
};

// The rotation of the angle-axis vector v.
__device__ cuda_pose_t angle_axis_pose(vec_t v) {
  cuda_pose_t out;
  float const angle = norm(v);
  if (angle > 0.f) {
    float const s = sinf(0.5f * angle) / angle;
    out.value[3] = s * v(0);
    out.value[4] = s * v(1);
    out.value[5] = s * v(2);
    out.value[6] = cosf(0.5f * angle);
  }
  return out;
}

// One warp per lane: one step of simulate_grasp. The contacts within their
// margins are gathered in evaluate_grasp_dynamics_contacts order; warp lane
// 0 runs the projected Gauss-Seidel sweep matrix-free, keeping w = J^T
// impulse, then steps the grasp and hands it to the next kinematics.
__global__ void simulation_kernel(round_view_t v, simulation_view_t sim) {
  int const l = warp_index();
  if (l >= v.lanes.count)
    return;
  unsigned const lane_id = threadIdx.x & 31;
  simulation_params_t const& p = sim.params;
  simulation_lane_t lane = sim.lanes[l];
  int const k = v.lane_problem[l];
  grasp_problem_layout_t const& layout = v.problems[k];
  grasp_simulation_entry_t const* entries = sim.entries + layout.simulation_offset;
  long const job = v.lane_job[l], base = job * v.queue.capacity;
  simulation_contact_t* contacts = sim.contacts + static_cast<long>(l) * simulation_max_contacts;
  int count = 0;
  for (int start = 0; start < layout.simulation_count; start += 32) {
    int const e = start + lane_id;
    bool take = false;
    if (e < layout.simulation_count) {
      long const index = base + entries[e].query;
      cuda_query_result_t const& r = v.results[index];
      take = !v.culled[index] && r.status == cuda_query_status_e::success && isfinite(r.gap) &&
             r.gap <= entries[e].margin;
    }
    unsigned const mask = __ballot_sync(full, take);
    int const at = count + __popc(mask & ((1u << lane_id) - 1u));
    if (take && at < simulation_max_contacts) {
      cuda_query_result_t const& r = v.results[base + entries[e].query];
      mat_t<6, 7> const& jac = v.hands[job * 2 * v.hand_stride + entries[e].hand].jac;
      vec_t n = load(r.normal);
      n = dot(n, n) < 1e-12f ? vec(0, 0, 1) : unit(n);
      vec_t const axis = fabsf(n(2)) < 0.9f ? vec(0, 0, 1) : vec(0, 1, 0);
      vec_t const t0 = unit(cross(n, axis));
      vec_t const t1 = unit(cross(n, t0));
      mat_t<1, 7> const d_gap = grasp_derivative<1>(r.d_gap, jac);
      mat_t<3, 7> const d_point = grasp_derivative<3>(r.d_point_first, jac);
      simulation_contact_t& c = contacts[at];
      for (int col = 0; col < 7; ++col) {
        c.J[0][col] = p.dt * d_gap(0, col);
        c.J[1][col] = p.dt * (t0(0) * d_point(0, col) + t0(1) * d_point(1, col) + t0(2) * d_point(2, col));
        c.J[2][col] = p.dt * (t1(0) * d_point(0, col) + t1(1) * d_point(1, col) + t1(2) * d_point(2, col));
      }
      c.g[0] = p.error_reduction_ratio * r.gap;
      c.g[1] = c.g[2] = 0.f;
    }
    count += __popc(mask);
  }
  if (count > simulation_max_contacts) {
    lane.overflow = 1;
    count = simulation_max_contacts;
  }
  __syncwarp();
  if (lane_id != 0)
    return;

  simulation_problem_t const& problem = sim.problems[k];
  float const inertia_inv = 1.f / (1.f + p.dt * p.damping);
  float effort[7] = {};
  for (int a = 0; a < 3; ++a)
    effort[a] = p.approach_force * (problem.target[a] - lane.grasp.value[a]);
  effort[6] = -p.closing_effort;
  float free_velocity[7], w[7] = {};
  for (int a = 0; a < 7; ++a)
    free_velocity[a] =
        lane.velocity[a] + p.dt * inertia_inv * (effort[a] - p.damping * lane.velocity[a]);
  for (int i = 0; i < count; ++i) {
    simulation_contact_t& c = contacts[i];
    for (int r = 0; r < 3; ++r) {
      float sq = 0.f;
      for (int a = 0; a < 7; ++a) {
        c.g[r] += c.J[r][a] * free_velocity[a];
        sq += c.J[r][a] * c.J[r][a];
      }
      float const diagonal = inertia_inv * sq;
      c.diag_inv[r] = diagonal > 1e-9f ? 1.f / diagonal : 0.f;
      c.impulse[r] = 0.f;
    }
  }
  for (int iter = 0; iter < p.pgs_iters; ++iter)
    for (int i = 0; i < count; ++i) {
      simulation_contact_t& c = contacts[i];
      float local[3];
      for (int r = 0; r < 3; ++r) {
        float residual = c.g[r];
        for (int a = 0; a < 7; ++a)
          residual += inertia_inv * c.J[r][a] * w[a];
        local[r] = c.impulse[r] - residual * c.diag_inv[r];
      }
      // project_cone
      local[0] = fmaxf(0.f, local[0]);
      float const tangent = sqrtf(local[1] * local[1] + local[2] * local[2]);
      float const limit = p.friction * local[0];
      if (tangent > limit) {
        float const scale = limit <= 0.f ? 0.f : limit / tangent;
        local[1] *= scale;
        local[2] *= scale;
      }
      for (int r = 0; r < 3; ++r) {
        float const delta = local[r] - c.impulse[r];
        for (int a = 0; a < 7; ++a)
          w[a] += c.J[r][a] * delta;
        c.impulse[r] = local[r];
      }
    }

  float* record = sim.trajectory + (static_cast<long>(l) * p.steps + lane.step) * 8;
  for (int a = 0; a < 7; ++a)
    record[a] = lane.grasp.value[a];
  record[7] = lane.opening;
  if (lane.step == p.steps - 1)
    for (int a = 0; a < 7; ++a)
      lane.velocity_last[a] = lane.velocity[a];
  for (int a = 0; a < 7; ++a)
    lane.velocity[a] = free_velocity[a] + inertia_inv * w[a];
  // apply_grasp_step: translate in the frame, rotate in the grasp frame.
  cuda_pose_t stepped = normalized_pose(compose(
      lane.grasp, angle_axis_pose(vec(lane.velocity[3], lane.velocity[4], lane.velocity[5]) * p.dt)));
  for (int a = 0; a < 3; ++a)
    stepped.value[a] = lane.grasp.value[a] + p.dt * lane.velocity[a];
  lane.grasp = stepped;
  lane.opening = fminf(fmaxf(lane.opening + p.dt * lane.velocity[6], problem.opening_lower),
                       problem.opening_upper);
  ++lane.step;
  sim.lanes[l] = lane;
  grasp_lane_state_t& pose = v.lanes.lanes[l];
  pose.trial_frame_from_grasp = lane.grasp;
  pose.trial_opening = lane.opening;
}

// A job's query slots keep their pair across rounds, so contact queries
// start from the previous round's normal.
cuda_direction_config_t warm_queries() {
  cuda_direction_config_t config;
  config.warm_start = true;
  return config;
}

template <typename T>
T* upload_all(Buffer<T>& buffer, std::vector<T> const& values, cudaStream_t stream) {
  buffer.resize(values.size());
  buffer.upload(std::span<T const>{values}, stream);
  return buffer.get();
}

void launched(char const* operation) {
  check(cudaGetLastError(), operation);
}
} // namespace

struct GraspLaneRunner::storage_t {
  Buffer<grasp_problem_layout_t> problems;
  Buffer<grasp_hand_t> hand_models;
  Buffer<grasp_assembly_t> assemblies;
  Buffer<cuda_pose_t> phase_from_ref, poses;
  Buffer<float> openings, query_margin, duals, force_state;
  Buffer<int> lane_problem, lane_job, job_lane, hand_view, query_counts, force_counts, active;
  Buffer<cuda_query_t> queries;
  Buffer<cuda_query_result_t> results;
  Buffer<unsigned> queue_indices, queue_counts;
  Buffer<unsigned char> culled;
  Buffer<grasp_obstacle_row_t> rows;
  Buffer<int> hand_key_counts, hand_keys, query_hand;
  Buffer<bounds_t> hand_bounds, second_bounds;
  Buffer<grasp_lane_state_t> lanes;
  Buffer<grasp_value_t> values;
  Buffer<grasp_row_t> lane_rows;
  Buffer<grasp_hand_body_t> hands;
  Buffer<grasp_force_feature_t> features;
  Buffer<grasp_force_contact_t> contacts;
  Buffer<grasp_force_job_t> force_jobs;
  Buffer<grasp_simulation_entry_t> simulation_entries;
  Buffer<simulation_problem_t> simulation_problems;
  Buffer<simulation_lane_t> simulation_lanes;
  Buffer<simulation_contact_t> simulation_contacts;
  Buffer<float> simulation_trajectory;
  Buffer<joint_lane_state_t> joint_lanes;
  Buffer<joint_problem_t> joint_problems;
  Buffer<float> joint_variables;
  round_view_t view{};
  joint_lanes_t joint{};

  // Prepares the batch with joint lanes at their starting variables; the
  // next evaluation fills buffer 0 of every lane.
  void prepare_joint(grasp_batch_t const& batch, std::span<int const> lane_problems,
                     std::span<joint_problem_t const> joints, std::span<float const> variables,
                     scene_data_t scene, cuda_body_t* bodies, cudaStream_t stream) {
    std::size_t const count = lane_problems.size();
    std::vector<cuda_pose_t> const poses(count);
    std::vector<float> const openings(count, 0.f);
    prepare(batch, lane_problems, poses, openings, scene, bodies, stream);
    std::vector<joint_problem_t> const joint_values(joints.begin(), joints.end());
    std::vector<float> const variable_values(variables.begin(), variables.end());
    joint_lanes.resize(count);
    joint = {joint_lanes.get(), upload_all(joint_problems, joint_values, stream),
             view.lane_problem, view.lanes, batch.solve.row_stride, static_cast<int>(count)};
    launch_joint_init(joint, upload_all(joint_variables, variable_values, stream), stream);
  }

  // A joint round: propose, evaluate, advance, and the unfinished count.
  void joint_round(grasp_batch_t const& batch, joint_solve_params_t const& params,
                   cudaStream_t stream) {
    int const threads = 128;
    launch_joint_propose(joint, params, stream);
    evaluate(batch, stream);
    launch_joint_advance(joint, params, stream);
    check(cudaMemsetAsync(view.active, 0, sizeof(int), stream), "joint active count");
    count_kernel<<<(view.lanes.count + threads - 1) / threads, threads, 0, stream>>>(view);
    launched("joint active count");
  }

  // Uploads the batch and its lanes and initializes every lane at its grasp.
  void prepare(grasp_batch_t const& batch, std::span<int const> lane_problems,
               std::span<cuda_pose_t const> lane_poses, std::span<float const> lane_openings,
               scene_data_t scene, cuda_body_t* bodies, cudaStream_t stream) {
    std::size_t const count = lane_poses.size();
    std::size_t const cap = batch.query_capacity;
    std::size_t const stride = batch.solve.row_stride;
    // Each lane's jobs use its problem's phase queries with their own job index.
    std::vector<int> problem_values(lane_problems.begin(), lane_problems.end());
    std::vector<int> job_values, first_jobs;
    for (std::size_t l = 0; l < count; ++l) {
      first_jobs.push_back(static_cast<int>(job_values.size()));
      job_values.insert(job_values.end(), batch.problems[lane_problems[l]].phases,
                        static_cast<int>(l));
    }
    std::size_t const jobs = job_values.size();
    std::vector<cuda_query_t> all(jobs * cap);
    for (std::size_t j = 0; j < jobs; ++j) {
      int const l = job_values[j];
      grasp_problem_layout_t const& problem = batch.problems[lane_problems[l]];
      std::size_t const phase = problem.phase_offset + j - first_jobs[l];
      for (std::size_t q = 0; q < cap; ++q) {
        cuda_query_t query = batch.queries[phase * cap + q];
        query.job = static_cast<std::uint32_t>(j);
        all[j * cap + q] = query;
      }
    }
    round_view_t& v = view;
    v.scene = scene;
    v.scene.batch = jobs;
    v.scene_bodies = bodies;
    v.solve = batch.solve;
    v.problems = upload_all(problems, batch.problems, stream);
    v.hand_models = upload_all(hand_models, batch.hands, stream);
    v.assemblies = upload_all(assemblies, batch.assemblies, stream);
    v.lane_problem = upload_all(lane_problem, problem_values, stream);
    v.lane_job = upload_all(lane_job, first_jobs, stream);
    v.job_lane = upload_all(job_lane, job_values, stream);
    v.jobs = static_cast<int>(jobs);
    v.phase_from_ref = upload_all(phase_from_ref, batch.phase_from_ref, stream);
    v.hand_view = upload_all(hand_view, batch.hand_view, stream);
    v.queries = upload_all(queries, all, stream);
    v.query_margin = upload_all(query_margin, batch.query_margin, stream);
    v.query_counts = upload_all(query_counts, batch.query_counts, stream);
    v.rows = upload_all(rows, batch.rows, stream);
    v.hand_key_capacity = batch.hand_key_capacity;
    v.hand_key_counts = upload_all(hand_key_counts, batch.hand_key_counts, stream);
    v.hand_keys = upload_all(hand_keys, batch.hand_keys, stream);
    v.query_hand = upload_all(query_hand, batch.query_hand, stream);
    hand_bounds.resize(jobs * batch.hand_key_capacity);
    second_bounds.resize(jobs * cap);
    v.hand_bounds = hand_bounds.get();
    v.second_bounds = second_bounds.get();
    results.resize(jobs * cap);
    // No slot has a previous normal yet.
    check(cudaMemsetAsync(results.get(), 0, results.bytes(), stream), "grasp query results");
    culled.resize(jobs * cap);
    queue_indices.resize(jobs * cap);
    queue_counts.resize(3 * jobs);
    v.results = results.get();
    v.culled = culled.get();
    v.queue = {queue_indices.get(), queue_counts.get(), cap,
               static_cast<std::size_t>(batch.support_capacity), cap};
    lanes.resize(count);
    values.resize(2 * count);
    lane_rows.resize(2 * count * stride);
    duals.resize(count * stride);
    v.lanes = {lanes.get(), values.get(), lane_rows.get(), duals.get(), static_cast<int>(count)};
    hands.resize(jobs * 2 * batch.hand_stride);
    features.resize(count * max_contacts);
    contacts.resize(count * max_contacts);
    force_jobs.resize(5 * count);
    force_state.resize(count * 5 * max_contacts * 8);
    force_counts.resize(count);
    active.resize(1);
    v.hands = hands.get();
    v.hand_stride = batch.hand_stride;
    v.features = features.get();
    v.contacts = contacts.get();
    v.force_jobs = force_jobs.get();
    v.force_state = force_state.get();
    v.force_counts = force_counts.get();
    v.active = active.get();
    // Rows a lane does not use stay zero.
    check(cudaMemsetAsync(lane_rows.get(), 0, lane_rows.bytes(), stream), "grasp rows");

    std::vector<cuda_pose_t> pose_values(lane_poses.begin(), lane_poses.end());
    std::vector<float> opening_values(lane_openings.begin(), lane_openings.end());
    upload_all(poses, pose_values, stream);
    upload_all(openings, opening_values, stream);
    int const threads = 128;
    init_kernel<<<(static_cast<int>(count) + threads - 1) / threads, threads, 0, stream>>>(
        v, poses.get(), openings.get());
    launched("grasp lane init");
    second_bounds_kernel<<<static_cast<unsigned>((jobs * cap + threads - 1) / threads), threads, 0,
                           stream>>>(v);
    launched("grasp second bounds");
  }

  // Evaluates every unfinished lane's trial into its trial buffer.
  void evaluate(grasp_batch_t const& batch, cudaStream_t stream) {
    round_view_t const& v = view;
    int const count = v.lanes.count;
    int const threads = 128;
    kinematics_kernel<<<(v.jobs + threads - 1) / threads, threads, 0, stream>>>(v);
    launched("grasp kinematics");
    cull_kernel<<<(v.jobs + 3) / 4, threads, 0, stream>>>(v);
    launched("grasp culling");
    launch_queued_queries(v.scene, v.queries, v.results, v.queue, warm_queries(),
                          nullptr, stream);
    assemble_kernel<<<(count + 3) / 4, threads, 0, stream>>>(v);
    launched("grasp assembly");
    if (batch.force_enabled) {
      launch_grasp_force(v.force_jobs, 5 * count, v.contacts, v.force_state, batch.force, stream);
      envelope_kernel<<<(count + threads - 1) / threads, threads, 0, stream>>>(v);
      launched("grasp force envelope");
    }
  }

  // propose, evaluate, advance, and the count of unfinished lanes.
  void round(grasp_batch_t const& batch, cudaStream_t stream) {
    round_view_t const& v = view;
    int const threads = 128;
    launch_grasp_propose(v.lanes, v.solve, stream);
    evaluate(batch, stream);
    launch_grasp_advance(v.lanes, v.solve, stream);
    check(cudaMemsetAsync(v.active, 0, sizeof(int), stream), "grasp active count");
    count_kernel<<<(v.lanes.count + threads - 1) / threads, threads, 0, stream>>>(v);
    launched("grasp active count");
  }
};

GraspLaneRunner::GraspLaneRunner() : storage_(std::make_unique<storage_t>()) {
}

GraspLaneRunner::~GraspLaneRunner() = default;

int GraspLaneRunner::solve(grasp_batch_t const& batch, std::span<int const> lane_problem,
                           std::span<cuda_pose_t const> poses, std::span<float const> openings,
                           scene_data_t scene, cuda_body_t* bodies, cudaStream_t stream,
                           std::vector<grasp_lane_outcome_t>& outcomes) {
  storage_t& s = *storage_;
  s.prepare(batch, lane_problem, poses, openings, scene, bodies, stream);
  s.evaluate(batch, stream);
  launch_grasp_start(s.view.lanes, s.view.solve, stream);

  // One round as a graph, replayed between checks of the unfinished lanes.
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture grasp round");
  s.round(batch, stream);
  check(cudaStreamEndCapture(stream, &graph), "capture grasp round");
  check(cudaGraphInstantiate(&exec, graph, 0), "instantiate grasp round");
  int rounds = 0, active = 1;
  constexpr int rounds_per_check = 8;
  while (active > 0) {
    for (int k = 0; k < rounds_per_check; ++k)
      check(cudaGraphLaunch(exec, stream), "launch grasp round");
    rounds += rounds_per_check;
    check(cudaMemcpyAsync(&active, s.active.get(), sizeof(int), cudaMemcpyDeviceToHost, stream),
          "grasp active count");
    check(cudaStreamSynchronize(stream), "grasp rounds");
  }
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);

  std::vector<grasp_lane_state_t> const lanes = s.lanes.download(stream);
  outcomes.resize(lanes.size());
  for (std::size_t l = 0; l < lanes.size(); ++l)
    outcomes[l] = {lanes[l].frame_from_grasp, lanes[l].opening, lanes[l].total_iters,
                   lanes[l].alm_rounds};
  return rounds;
}

int GraspLaneRunner::solve_joint(grasp_batch_t const& batch, std::span<int const> lane_problem,
                                 std::span<joint_problem_t const> joints,
                                 joint_solve_params_t const& params,
                                 std::span<float const> variables, scene_data_t scene,
                                 cuda_body_t* bodies, cudaStream_t stream,
                                 std::vector<joint_lane_outcome_t>& outcomes) {
  storage_t& s = *storage_;
  s.prepare_joint(batch, lane_problem, joints, variables, scene, bodies, stream);
  s.evaluate(batch, stream);
  launch_joint_start(s.joint, params, stream);

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture joint round");
  s.joint_round(batch, params, stream);
  check(cudaStreamEndCapture(stream, &graph), "capture joint round");
  check(cudaGraphInstantiate(&exec, graph, 0), "instantiate joint round");
  int rounds = 0, active = 1;
  constexpr int rounds_per_check = 8;
  while (active > 0) {
    for (int k = 0; k < rounds_per_check; ++k)
      check(cudaGraphLaunch(exec, stream), "launch joint round");
    rounds += rounds_per_check;
    check(cudaMemcpyAsync(&active, s.active.get(), sizeof(int), cudaMemcpyDeviceToHost, stream),
          "joint active count");
    check(cudaStreamSynchronize(stream), "joint rounds");
  }
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);

  std::vector<joint_lane_state_t> const lanes = s.joint_lanes.download(stream);
  outcomes.resize(lanes.size());
  for (std::size_t l = 0; l < lanes.size(); ++l) {
    std::copy(lanes[l].x, lanes[l].x + joint_max_dim, outcomes[l].variables);
    outcomes[l].total_iters = lanes[l].total_iters;
    outcomes[l].alm_rounds = lanes[l].alm_rounds;
  }
  return rounds;
}

void GraspLaneRunner::simulate(grasp_batch_t const& batch, std::span<int const> lane_problem,
                               std::span<cuda_pose_t const> poses, std::span<float const> openings,
                               std::span<simulation_problem_t const> problems,
                               simulation_params_t const& params, scene_data_t scene,
                               cuda_body_t* bodies, cudaStream_t stream,
                               std::vector<simulation_outcome_t>& outcomes) {
  storage_t& s = *storage_;
  s.prepare(batch, lane_problem, poses, openings, scene, bodies, stream);
  std::size_t const count = poses.size();
  std::vector<simulation_lane_t> lanes(count);
  for (std::size_t l = 0; l < count; ++l) {
    lanes[l].grasp = poses[l];
    lanes[l].opening = openings[l];
  }
  std::vector<simulation_problem_t> const problem_values(problems.begin(), problems.end());
  s.simulation_contacts.resize(count * simulation_max_contacts);
  s.simulation_trajectory.resize(count * static_cast<std::size_t>(params.steps) * 8);
  simulation_view_t const sim{upload_all(s.simulation_entries, batch.simulation_entries, stream),
                              upload_all(s.simulation_problems, problem_values, stream),
                              upload_all(s.simulation_lanes, lanes, stream),
                              s.simulation_contacts.get(), s.simulation_trajectory.get(), params};

  // One step as a graph: kinematics, culling, queries and the step.
  round_view_t const& v = s.view;
  int const threads = 128;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture simulation step");
  kinematics_kernel<<<(v.jobs + threads - 1) / threads, threads, 0, stream>>>(v);
  launched("simulation kinematics");
  cull_kernel<<<(v.jobs + 3) / 4, threads, 0, stream>>>(v);
  launched("simulation culling");
  launch_queued_queries(v.scene, v.queries, v.results, v.queue, warm_queries(),
                        nullptr, stream);
  simulation_kernel<<<(v.lanes.count + 3) / 4, threads, 0, stream>>>(v, sim);
  launched("simulation step");
  check(cudaStreamEndCapture(stream, &graph), "capture simulation step");
  check(cudaGraphInstantiate(&exec, graph, 0), "instantiate simulation step");
  for (int step = 0; step < params.steps; ++step)
    check(cudaGraphLaunch(exec, stream), "launch simulation step");
  check(cudaStreamSynchronize(stream), "simulation steps");
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);

  std::vector<simulation_lane_t> const finished = s.simulation_lanes.download(stream);
  std::vector<float> const trajectory = s.simulation_trajectory.download(stream);
  std::size_t const stride = static_cast<std::size_t>(params.steps) * 8;
  outcomes.resize(count);
  for (std::size_t l = 0; l < count; ++l) {
    outcomes[l].trajectory.assign(trajectory.begin() + l * stride,
                                  trajectory.begin() + (l + 1) * stride);
    std::copy(finished[l].velocity_last, finished[l].velocity_last + 7, outcomes[l].velocity);
    outcomes[l].overflow = finished[l].overflow != 0;
  }
}

std::vector<joint_device_evaluation_t>
GraspLaneRunner::evaluate_joint(grasp_batch_t const& batch, std::span<int const> lane_problem,
                                std::span<joint_problem_t const> joints,
                                std::span<float const> variables, scene_data_t scene,
                                cuda_body_t* bodies, cudaStream_t stream) {
  storage_t& s = *storage_;
  s.prepare_joint(batch, lane_problem, joints, variables, scene, bodies, stream);
  s.evaluate(batch, stream);
  std::vector<grasp_value_t> const values = s.values.download(stream);
  std::vector<grasp_row_t> const rows = s.lane_rows.download(stream);
  std::vector<joint_lane_state_t> const lanes = s.joint_lanes.download(stream);
  std::size_t const stride = batch.solve.row_stride;
  std::vector<joint_device_evaluation_t> out(lane_problem.size());
  for (std::size_t l = 0; l < lane_problem.size(); ++l) {
    joint_problem_t const& joint = joints[lane_problem[l]];
    int const dof = joint.chain.dof, dim = joint.phases * dof + 1;
    joint_lane_state_t const& lane = lanes[l];
    // The grasp map of evaluate_joint: phase-0 joints through the grasp
    // Jacobian, the opening directly.
    auto mapped = [&](mat_t<7> const& v, std::vector<float>& target) {
      for (int c = 0; c < dim; ++c) {
        float sum = 0.f;
        if (c < dof)
          for (int r = 0; r < 6; ++r)
            sum += lane.grasp_jac[0].v[r * robot_max_dof + c] * v.v[r];
        else if (c == dof)
          sum = v.v[6];
        target.push_back(sum);
      }
    };
    grasp_value_t const& value = values[2 * l];
    joint_device_evaluation_t& e = out[l];
    e.objective = value.objective;
    e.score = value.score;
    mapped(value.grad, e.grad);
    int const row_count = batch.problems[lane_problem[l]].row_count;
    for (int r = 0; r < row_count; ++r) {
      grasp_row_t const& row = rows[2 * l * stride + r];
      e.c_ineq.push_back(row.value);
      mapped(row.jac, e.jac_ineq);
    }
    int const L = joint.limit_count;
    for (int p = 0; p < joint.phases; ++p)
      for (int k = 0; k < 2 * L; ++k) {
        joint_limit_t const& limit = joint.limits[k % L];
        int const variable = (p == 0 ? 0 : dof + 1 + (p - 1) * dof) + limit.index;
        float const position = limit.coefficient * lane.x[variable] + limit.offset;
        e.c_ineq.push_back(k < L ? position - limit.upper : limit.lower - position);
        for (int c = 0; c < dim; ++c)
          e.jac_ineq.push_back(c == variable ? (k < L ? limit.coefficient : -limit.coefficient)
                                             : 0.f);
      }
    if (joint.phases > 1)
      for (int r = 0; r < 2; ++r) {
        e.c_eq.push_back(lane.eq[0][r]);
        e.jac_eq.insert(e.jac_eq.end(), lane.eq_jac[0][r], lane.eq_jac[0][r] + dim);
      }
  }
  return out;
}

std::vector<grasp_device_evaluation_t>
GraspLaneRunner::evaluate(grasp_batch_t const& batch, std::span<int const> lane_problem,
                          std::span<cuda_pose_t const> poses, std::span<float const> openings,
                          scene_data_t scene, cuda_body_t* bodies, cudaStream_t stream) {
  storage_t& s = *storage_;
  s.prepare(batch, lane_problem, poses, openings, scene, bodies, stream);
  s.evaluate(batch, stream);
  std::vector<grasp_value_t> const values = s.values.download(stream);
  std::vector<grasp_row_t> const rows = s.lane_rows.download(stream);
  std::size_t const stride = batch.solve.row_stride;
  std::vector<grasp_device_evaluation_t> out(poses.size());
  for (std::size_t l = 0; l < poses.size(); ++l) {
    grasp_value_t const& value = values[2 * l];
    out[l].value[0] = value.objective;
    out[l].value[1] = value.score;
    for (int k = 0; k < 7; ++k)
      out[l].value[2 + k] = value.grad.v[k];
    int const row_count = batch.problems[lane_problem[l]].row_count;
    for (int r = 0; r < row_count; ++r) {
      grasp_row_t const& row = rows[2 * l * stride + r];
      out[l].rows.push_back(row.value);
      out[l].rows.insert(out[l].rows.end(), row.jac.v, row.jac.v + 7);
    }
  }
  return out;
}

} // namespace stacking_core::cuda_detail
