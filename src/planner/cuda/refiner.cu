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
    int const count = v.query_counts[phase];
    for (int start = 0; start < count; start += 32) {
      int const q = start + lane_id;
      bool evaluate = false, support = false;
      if (q < count) {
        cuda_query_t const& query = v.queries[base + q];
        support = query.kind == cuda_query_kind_e::ground;
        bool const target = p == 0 && q >= problem.target_query;
        evaluate = target ||
                   query_may_reach(v.scene, v.scene_bodies + static_cast<long>(job) * v.scene.body_capacity, query,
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

__global__ void count_kernel(round_view_t v) {
  int const l = thread_index();
  if (l < v.lanes.count && !v.lanes.lanes[l].done)
    atomicAdd(v.active, 1);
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
  Buffer<grasp_lane_state_t> lanes;
  Buffer<grasp_value_t> values;
  Buffer<grasp_row_t> lane_rows;
  Buffer<grasp_hand_body_t> hands;
  Buffer<grasp_force_feature_t> features;
  Buffer<grasp_force_contact_t> contacts;
  Buffer<grasp_force_job_t> force_jobs;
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
    results.resize(jobs * cap);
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
    launch_queued_queries(v.scene, v.queries, v.results, v.queue, cuda_direction_config_t{},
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
