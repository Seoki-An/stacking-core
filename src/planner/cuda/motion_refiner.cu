#include "../../cuda/runtime.hpp"
#include "cull.cuh"
#include "motion_lane.cuh"
#include "motion_refiner.hpp"

namespace stacking_core::cuda_detail {
namespace {
constexpr unsigned full = 0xffffffffu;
constexpr int S = motion_max_steps, D = robot_max_dof;

struct motion_view_t {
  scene_data_t scene;
  cuda_body_t* scene_bodies;
  motion_layout_t const* layouts;
  motion_problem_layout_t const* problems;
  motion_pair_t const* pairs;
  motion_key_t const* keys;
  cuda_query_t const* templates;
  int const* moving_view;
  motion_segment_t const* segments;
  motion_lane_t* lanes;
  int lane_count;
  // Each lane's first job and multiplier offset, and each job's lane and
  // pair-slot offset.
  int const* lane_job;
  int const* dual_offset;
  int const* job_lane;
  int const* job_slot;
  int jobs;
  float* duals;
  float* violations;
  float* grads;
  motion_sample_t* samples;
  motion_collision_t* collision;
  cuda_query_t* queries;
  cuda_query_result_t* results;
  int* slots;
  query_queue_t queue;
  int* fallback;
  // Per lane: whether a contact query of the current evaluation failed.
  int* failed;
  int* active;
};

__device__ int thread_index() {
  return blockIdx.x * blockDim.x + threadIdx.x;
}

__device__ int warp_index() {
  return thread_index() / 32;
}

__device__ bool lane_active(motion_view_t const& v, int l) {
  return v.lanes[l].phase < motion_phase_e::final && !v.fallback[l];
}

__global__ void init_kernel(motion_view_t v) {
  int const l = thread_index();
  if (l >= v.lane_count)
    return;
  motion_segment_t const& segment = v.segments[l];
  motion_problem_layout_t const& problem = v.problems[segment.problem];
  motion_lane_start(v.lanes[l], v.layouts[segment.problem], problem.params, segment.steps,
                    segment.path);
  v.fallback[l] = 0;
  v.failed[l] = 0;
  for (int i = 0; i < segment.steps * problem.key_count; ++i)
    v.duals[v.dual_offset[l] + i] = 0.f;
}

// The moving bodies of each lane's requested path at every sample; their
// poses go to the scene.
__global__ void kinematics_kernel(motion_view_t v) {
  int const job = warp_index();
  if (job >= v.jobs)
    return;
  int const l = v.job_lane[job];
  if (!lane_active(v, l))
    return;
  warp_lane_t const w{static_cast<int>(threadIdx.x & 31), 32};
  int const t = job - v.lane_job[l];
  int const k = v.segments[l].problem;
  motion_layout_t const& layout = v.layouts[k];
  motion_sample_t& sample = v.samples[job];
  motion_sample_kinematics(layout, motion_lane_path(v.lanes[l]) + t * layout.chain.dof, sample,
                           w);
  cuda_body_t* bodies = v.scene_bodies + static_cast<long>(job) * v.scene.body_capacity;
  for (int m = w.id; m < layout.moving_count; m += w.count)
    bodies[v.moving_view[v.problems[k].moving_offset + m]].frame_from_body = sample.pose[m];
}

// One warp per job: the pairs that may contribute are compacted into query
// slots, ground queries first, in pair order. A pair is culled when its key
// has no multiplier and its bounds prove it beyond both its margins.
__global__ void cull_kernel(motion_view_t v) {
  int const job = warp_index();
  if (job >= v.jobs)
    return;
  int const l = v.job_lane[job];
  unsigned const lane_id = threadIdx.x & 31;
  long const base = static_cast<long>(job) * v.queue.capacity;
  unsigned supports = 0, contacts = 0;
  if (lane_active(v, l)) {
    motion_lane_t const& lane = v.lanes[l];
    int const t = job - v.lane_job[l];
    int const k = v.segments[l].problem;
    motion_problem_layout_t const& problem = v.problems[k];
    motion_layout_t const& layout = v.layouts[k];
    float const* duals = motion_lane_alm(lane, problem.params)
                             ? v.duals + v.dual_offset[l] + t * problem.key_count
                             : nullptr;
    bool const target_sample = motion_target_sample(t, lane.steps);
    cuda_body_t const* bodies = v.scene_bodies + static_cast<long>(job) * v.scene.body_capacity;
    int* slots = v.slots + v.job_slot[job];
    bool overflow = false;
    for (int start = 0; start < problem.pair_count; start += 32) {
      int const i = start + lane_id;
      bool evaluate = false, support = false;
      cuda_query_t query;
      if (i < problem.pair_count) {
        motion_pair_t const& pair = v.pairs[problem.pair_offset + i];
        query = v.templates[problem.pair_offset + i];
        support = query.kind == cuda_query_kind_e::ground;
        evaluate = !pair.target || target_sample;
        if (evaluate && (duals == nullptr || duals[pair.key] == 0.f))
          evaluate = query_may_reach(
              v.scene, bodies, query,
              fmaxf(layout.weights.collision_margin, pair.feasibility_margin));
      }
      unsigned const support_mask = __ballot_sync(full, evaluate && support);
      unsigned const contact_mask = __ballot_sync(full, evaluate && !support);
      unsigned const below = (1u << lane_id) - 1u;
      if (i < problem.pair_count) {
        int slot = -1;
        if (evaluate) {
          unsigned const index = support ? supports + __popc(support_mask & below)
                                         : contacts + __popc(contact_mask & below);
          unsigned const offset = support ? 0u : static_cast<unsigned>(motion_support_slots);
          unsigned const limit = support ? motion_support_slots
                                         : motion_query_slots - motion_support_slots;
          if (index < limit) {
            slot = static_cast<int>(offset + index);
            query.job = static_cast<std::uint32_t>(job);
            v.queries[base + slot] = query;
            v.queue.indices[base + (support ? 0 : v.queue.contact_offset) + index] = slot;
          } else {
            overflow = true;
          }
        }
        slots[i] = slot;
      }
      supports += __popc(support_mask);
      contacts += __popc(contact_mask);
    }
    if (__any_sync(full, overflow) && lane_id == 0)
      v.fallback[l] = 1;
    supports = min(supports, static_cast<unsigned>(motion_support_slots));
    contacts = min(contacts, static_cast<unsigned>(motion_query_slots - motion_support_slots));
  }
  if (lane_id == 0) {
    v.queue.counts[3 * job] = supports;
    v.queue.counts[3 * job + 1] = contacts;
    v.queue.counts[3 * job + 2] = 0;
  }
}

struct slot_result_t {
  cuda_query_result_t const* results;
  int const* slots;
  __device__ cuda_query_result_t const* operator()(int i) const {
    int const slot = slots[i];
    return slot < 0 ? nullptr : results + slot;
  }
};

// One warp per job: the collision terms of the lane's sample.
__global__ void collision_kernel(motion_view_t v) {
  int const job = warp_index();
  if (job >= v.jobs)
    return;
  int const l = v.job_lane[job];
  if (!lane_active(v, l))
    return;
  motion_lane_t const& lane = v.lanes[l];
  int const t = job - v.lane_job[l];
  int const k = v.segments[l].problem;
  motion_problem_layout_t const& problem = v.problems[k];
  cuda_query_result_t const* results = v.results + static_cast<long>(job) * v.queue.capacity;
  int const* slots = v.slots + v.job_slot[job];
  // A failed query has no usable derivative: the lane steps around it.
  bool failed = false;
  for (int i = threadIdx.x & 31; i < problem.pair_count; i += 32)
    failed = failed || (slots[i] >= 0 && results[slots[i]].status != cuda_query_status_e::success);
  if (__any_sync(full, failed)) {
    if ((threadIdx.x & 31) == 0)
      v.failed[l] = 1;
    return;
  }
  bool const alm = motion_lane_alm(lane, problem.params);
  float* violations = v.violations + v.dual_offset[l] + t * problem.key_count;
  motion_collision_t const terms = motion_collision_terms(
      v.layouts[k], v.pairs + problem.pair_offset, v.keys + problem.key_offset,
      problem.pair_count, problem.key_count, t, lane.steps, v.samples[job],
      slot_result_t{results, slots},
      alm ? v.duals + v.dual_offset[l] + t * problem.key_count : nullptr, lane.beta, violations);
  if ((threadIdx.x & 31) == 0)
    v.collision[job] = terms;
}

// The lane's evaluation: path terms plus every sample's collision terms.
__device__ motion_eval_view_t lane_evaluation(motion_view_t const& v, int l,
                                              warp_lane_t const& w = {}) {
  motion_segment_t const& segment = v.segments[l];
  motion_lane_t const& lane = v.lanes[l];
  motion_layout_t const& layout = v.layouts[segment.problem];
  int const dof = layout.chain.dof;
  float* grad = v.grads + static_cast<long>(l) * S * D;
  float cost = motion_path_terms(layout, lane.steps, motion_lane_path(lane), segment.q_init,
                                 segment.q_goal, segment.tool_goal, grad, w);
  motion_collision_t const* collision = v.collision + v.lane_job[l];
  float collision_cost = 0.f, max_violation = 0.f;
  for (int t = w.id; t < lane.steps; t += w.count) {
    collision_cost += collision[t].cost;
    max_violation = fmaxf(max_violation, collision[t].max_violation);
  }
  for (int i = w.id; i < lane.steps * dof; i += w.count)
    grad[i] += collision[i / dof].grad(i % dof);
  cost += w.sum(collision_cost);
  max_violation = w.max(max_violation);
  w.sync();
  return {cost, grad, max_violation, v.violations + v.dual_offset[l]};
}

// One warp per lane.
__global__ void lane_kernel(motion_view_t v) {
  int const l = warp_index();
  if (l >= v.lane_count || !lane_active(v, l))
    return;
  warp_lane_t const w{static_cast<int>(threadIdx.x & 31), 32};
  motion_segment_t const& segment = v.segments[l];
  motion_problem_layout_t const& problem = v.problems[segment.problem];
  if (v.failed[l]) {
    w.sync();
    if (w.leader())
      v.failed[l] = 0;
    if (!motion_lane_failed(v.lanes[l], v.layouts[segment.problem], w) && w.leader())
      v.fallback[l] = 1;
    return;
  }
  motion_lane_advance(v.lanes[l], v.layouts[segment.problem], problem.params,
                      lane_evaluation(v, l, w), v.duals + v.dual_offset[l], problem.key_count, w);
}

// Records the evaluation of each lane's initial path, for tests.
__global__ void record_kernel(motion_view_t v, float* costs, float* max_violations) {
  int const l = thread_index();
  if (l >= v.lane_count || !lane_active(v, l))
    return;
  motion_eval_view_t const eval = lane_evaluation(v, l);
  costs[l] = v.failed[l] ? NAN : eval.cost;
  max_violations[l] = eval.max_violation;
}

__global__ void count_kernel(motion_view_t v) {
  int const l = thread_index();
  if (l < v.lane_count && lane_active(v, l))
    atomicAdd(v.active, 1);
}

template <typename T>
T* upload_all(Buffer<T>& buffer, std::vector<T> const& values, cudaStream_t stream) {
  buffer.resize(std::max<std::size_t>(1, values.size()));
  buffer.upload(std::span<T const>{values}, stream);
  return buffer.get();
}

void launched(char const* operation) {
  check(cudaGetLastError(), operation);
}
} // namespace

struct MotionLaneRunner::storage_t {
  Buffer<motion_layout_t> layouts;
  Buffer<motion_problem_layout_t> problems;
  Buffer<motion_pair_t> pairs;
  Buffer<motion_key_t> keys;
  Buffer<cuda_query_t> templates, queries;
  Buffer<cuda_query_result_t> results;
  Buffer<int> moving_view, lane_job, dual_offset, job_lane, job_slot, slots, fallback, failed,
      active;
  Buffer<unsigned> queue_indices, queue_counts;
  Buffer<motion_segment_t> segments;
  Buffer<motion_lane_t> lanes;
  Buffer<float> duals, violations, grads, costs, max_violations;
  Buffer<motion_sample_t> samples;
  Buffer<motion_collision_t> collision;
  motion_view_t view{};

  void prepare(motion_batch_t const& batch, std::span<motion_segment_t const> segment_values,
               scene_data_t scene, cuda_body_t* bodies, cudaStream_t stream) {
    std::size_t const count = segment_values.size();
    std::vector<int> lane_jobs, dual_offsets, job_lanes, job_slots;
    int jobs = 0, duals_total = 0, slots_total = 0;
    for (std::size_t l = 0; l < count; ++l) {
      motion_segment_t const& segment = segment_values[l];
      motion_problem_layout_t const& problem = batch.problems[segment.problem];
      lane_jobs.push_back(jobs);
      dual_offsets.push_back(duals_total);
      for (int t = 0; t < segment.steps; ++t) {
        job_lanes.push_back(static_cast<int>(l));
        job_slots.push_back(slots_total);
        slots_total += problem.pair_count;
      }
      jobs += segment.steps;
      duals_total += segment.steps * problem.key_count;
    }
    std::vector<motion_segment_t> segment_copy(segment_values.begin(), segment_values.end());
    motion_view_t& v = view;
    v.scene = scene;
    v.scene.batch = jobs;
    v.scene_bodies = bodies;
    v.layouts = upload_all(layouts, batch.layouts, stream);
    v.problems = upload_all(problems, batch.problems, stream);
    v.pairs = upload_all(pairs, batch.pairs, stream);
    v.keys = upload_all(keys, batch.keys, stream);
    v.templates = upload_all(templates, batch.queries, stream);
    v.moving_view = upload_all(moving_view, batch.moving_view, stream);
    v.segments = upload_all(segments, segment_copy, stream);
    v.lane_job = upload_all(lane_job, lane_jobs, stream);
    v.dual_offset = upload_all(dual_offset, dual_offsets, stream);
    v.job_lane = upload_all(job_lane, job_lanes, stream);
    v.job_slot = upload_all(job_slot, job_slots, stream);
    v.lane_count = static_cast<int>(count);
    v.jobs = jobs;
    std::size_t const cap = motion_query_slots;
    lanes.resize(count);
    duals.resize(std::max(1, duals_total));
    violations.resize(std::max(1, duals_total));
    grads.resize(count * S * D);
    samples.resize(jobs);
    collision.resize(jobs);
    queries.resize(jobs * cap);
    results.resize(jobs * cap);
    slots.resize(std::max(1, slots_total));
    queue_indices.resize(jobs * cap);
    queue_counts.resize(3 * jobs);
    fallback.resize(count);
    failed.resize(count);
    active.resize(1);
    v.lanes = lanes.get();
    v.duals = duals.get();
    v.violations = violations.get();
    v.grads = grads.get();
    v.samples = samples.get();
    v.collision = collision.get();
    v.queries = queries.get();
    v.results = results.get();
    v.slots = slots.get();
    v.queue = {queue_indices.get(), queue_counts.get(), cap,
               static_cast<std::size_t>(motion_support_slots), cap};
    v.fallback = fallback.get();
    v.failed = failed.get();
    v.active = active.get();
    int const threads = 128;
    init_kernel<<<(static_cast<int>(count) + threads - 1) / threads, threads, 0, stream>>>(v);
    launched("motion lane init");
  }

  // Evaluates every active lane's requested path into its collision terms.
  void evaluate(cudaStream_t stream) {
    motion_view_t const& v = view;
    int const threads = 128;
    kinematics_kernel<<<(v.jobs + 3) / 4, threads, 0, stream>>>(v);
    launched("motion kinematics");
    cull_kernel<<<(v.jobs + 3) / 4, threads, 0, stream>>>(v);
    launched("motion culling");
    launch_queued_queries(v.scene, v.queries, v.results, v.queue, cuda_direction_config_t{},
                          nullptr, stream);
    collision_kernel<<<(v.jobs + 3) / 4, threads, 0, stream>>>(v);
    launched("motion collision terms");
  }

  void round(cudaStream_t stream) {
    motion_view_t const& v = view;
    int const threads = 128;
    evaluate(stream);
    lane_kernel<<<(v.lane_count + 3) / 4, threads, 0, stream>>>(v);
    launched("motion lane step");
    check(cudaMemsetAsync(v.active, 0, sizeof(int), stream), "motion active count");
    count_kernel<<<(v.lane_count + threads - 1) / threads, threads, 0, stream>>>(v);
    launched("motion active count");
  }
};

MotionLaneRunner::MotionLaneRunner() : storage_(std::make_unique<storage_t>()) {
}

MotionLaneRunner::~MotionLaneRunner() = default;

int MotionLaneRunner::solve(motion_batch_t const& batch, std::span<motion_segment_t const> segments,
                            scene_data_t scene, cuda_body_t* bodies, cudaStream_t stream,
                            std::vector<motion_segment_outcome_t>& outcomes) {
  storage_t& s = *storage_;
  s.prepare(batch, segments, scene, bodies, stream);
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture motion round");
  s.round(stream);
  check(cudaStreamEndCapture(stream, &graph), "capture motion round");
  check(cudaGraphInstantiate(&exec, graph, 0), "instantiate motion round");
  int rounds = 0, active = static_cast<int>(segments.size());
  constexpr int rounds_per_check = 8;
  while (active > 0) {
    for (int k = 0; k < rounds_per_check; ++k)
      check(cudaGraphLaunch(exec, stream), "launch motion round");
    rounds += rounds_per_check;
    check(cudaMemcpyAsync(&active, s.active.get(), sizeof(int), cudaMemcpyDeviceToHost, stream),
          "motion active count");
    check(cudaStreamSynchronize(stream), "motion rounds");
  }
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  std::vector<motion_lane_t> const lanes = s.lanes.download(stream);
  std::vector<int> const fallback = s.fallback.download(stream);
  outcomes.assign(segments.size(), motion_segment_outcome_t{});
  for (std::size_t l = 0; l < segments.size(); ++l) {
    motion_segment_outcome_t& out = outcomes[l];
    std::copy(lanes[l].path, lanes[l].path + S * D, out.path);
    out.iters = lanes[l].iters;
    out.converged = lanes[l].converged;
    out.path_change = lanes[l].path_change;
    out.fallback = fallback[l];
  }
  return rounds;
}

std::vector<motion_device_evaluation_t>
MotionLaneRunner::evaluate(motion_batch_t const& batch, std::span<motion_segment_t const> segments,
                           scene_data_t scene, cuda_body_t* bodies, cudaStream_t stream) {
  storage_t& s = *storage_;
  s.prepare(batch, segments, scene, bodies, stream);
  s.evaluate(stream);
  s.costs.resize(segments.size());
  s.max_violations.resize(segments.size());
  int const threads = 128;
  record_kernel<<<(static_cast<int>(segments.size()) + threads - 1) / threads, threads, 0,
                  stream>>>(s.view, s.costs.get(), s.max_violations.get());
  launched("motion evaluation record");
  std::vector<float> const costs = s.costs.download(stream);
  std::vector<float> const max_violations = s.max_violations.download(stream);
  std::vector<float> const grads = s.grads.download(stream);
  std::vector<int> const fallback = s.fallback.download(stream);
  std::vector<motion_device_evaluation_t> out(segments.size());
  for (std::size_t l = 0; l < segments.size(); ++l) {
    int const dof = batch.layouts[segments[l].problem].chain.dof;
    out[l].cost = fallback[l] ? NAN : costs[l];
    out[l].max_violation = max_violations[l];
    out[l].grad.assign(grads.begin() + l * S * D,
                       grads.begin() + l * S * D + segments[l].steps * dof);
  }
  return out;
}

} // namespace stacking_core::cuda_detail
