#include "../../src/cuda/packing.hpp"
#include "../../src/planner/cuda/motion_lane.cuh"
#include "../../src/planner/motion_detail.hpp"
#include "motion_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <source_location>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace stacking_core;
using cuda_detail::motion_lane_t;
using cuda_detail::motion_layout_t;
using cuda_detail::motion_phase_e;
using cuda_detail::motion_solve_params_t;
using motion_detail::path_evaluation_t;
using motion_detail::segment_lane_t;

constexpr int steps = 12;
constexpr int S = cuda_detail::motion_max_steps, D = cuda_detail::robot_max_dof;

void require(bool condition,
             std::source_location location = std::source_location::current()) {
  if (!condition)
    throw std::runtime_error("motion lane test requirement failed at line " +
                             std::to_string(location.line()));
}

void check(cudaError_t error) {
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}

template <typename T> T* upload(std::vector<T> const& values) {
  T* out = nullptr;
  check(cudaMalloc(&out, std::max<std::size_t>(1, values.size()) * sizeof(T)));
  if (!values.empty())
    check(cudaMemcpy(out, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
  return out;
}

template <typename T> std::vector<T> download(T const* values, std::size_t size) {
  std::vector<T> out(size);
  check(cudaMemcpy(out.data(), values, size * sizeof(T), cudaMemcpyDeviceToHost));
  return out;
}

__global__ void start_kernel(motion_layout_t const* layout, motion_solve_params_t p,
                             float const* paths, int count, motion_lane_t* lanes) {
  int const l = blockIdx.x * blockDim.x + threadIdx.x;
  if (l < count)
    cuda_detail::motion_lane_start(lanes[l], *layout, p, steps, paths + l * S * D);
}

// One evaluation per lane: cost and largest violation, then S x D gradients
// and S x K violations and multipliers.
__global__ void advance_kernel(motion_layout_t const* layout, motion_solve_params_t p,
                               motion_lane_t* lanes, int count, float const* costs,
                               float const* max_violations, float const* grads,
                               float const* violations, float* duals, int keys) {
  int const l = blockIdx.x * blockDim.x + threadIdx.x;
  if (l >= count)
    return;
  cuda_detail::motion_eval_view_t const eval{costs[l], grads + l * S * D, max_violations[l],
                                             violations + l * S * keys};
  cuda_detail::motion_lane_advance(lanes[l], *layout, p, eval, duals + l * S * keys, keys);
}

struct problem_t {
  motion_fixture::problem_t fixture;
  cuda_detail::motion_problem_tables_t tables;
  motion_detail::joint_bounds_t bounds;
  motion_solve_params_t params;
  int dof = 0, keys = 0;
};

int key_index(problem_t const& p, planner_detail::collision_key_t const& key) {
  for (int k = 0; k < p.keys; ++k) {
    auto const& value = p.tables.keys[k];
    if (EntityId{std::min(value.first, value.second)} == key.first &&
        EntityId{std::max(value.first, value.second)} == key.second)
      return k;
  }
  throw std::runtime_error("unknown collision key");
}

// The evaluation's (sample, key) violations, -infinity where absent.
void put_violations(problem_t const& p, path_evaluation_t const& eval, float* out) {
  std::fill(out, out + S * p.keys, -std::numeric_limits<float>::infinity());
  for (auto const& [key, c] : eval.collision_violations)
    out[key.sample * p.keys + key_index(p, key)] = static_cast<float>(c);
}

void put_duals(problem_t const& p, planner_detail::collision_alm_state_t const& alm, float* out) {
  std::fill(out, out + S * p.keys, 0.f);
  for (auto const& [key, lambda] : alm.duals)
    out[key.sample * p.keys + key_index(p, key)] = static_cast<float>(lambda);
}

planner_detail::collision_alm_state_t alm_from(problem_t const& p, float beta,
                                               float const* duals) {
  planner_detail::collision_alm_state_t out{.beta = beta, .duals = {}};
  for (int t = 0; t < steps; ++t)
    for (int k = 0; k < p.keys; ++k)
      if (duals[t * p.keys + k] != 0.f) {
        auto const& key = p.tables.keys[k];
        out.duals[{t, EntityId{std::min(key.first, key.second)},
                   EntityId{std::max(key.first, key.second)}}] = duals[t * p.keys + k];
      }
  return out;
}

void put_path(std::vector<Eigen::VectorXd> const& path, int dof, float* out) {
  for (std::size_t t = 0; t < path.size(); ++t)
    for (int d = 0; d < dof && path[t].size() == dof; ++d)
      out[t * dof + d] = static_cast<float>(path[t](d));
}

struct segment_t {
  std::vector<Eigen::VectorXd> path;
  Eigen::VectorXd q_init, q_goal;
  pose_t tool_goal;
};

path_evaluation_t evaluate(problem_t const& p, segment_t const& s,
                           std::vector<Eigen::VectorXd> const& path,
                           planner_detail::collision_alm_state_t const* alm) {
  return motion_detail::evaluate_motion_path(p.fixture.scene, p.fixture.robot,
                                             p.fixture.attachment, p.fixture.config, path,
                                             s.q_init, s.q_goal, s.tool_goal, alm);
}

struct transition_t {
  int segment = 0;
  segment_lane_t before;
  path_evaluation_t eval;
  segment_lane_t after;
};

struct max_error_t {
  char const* name;
  double max = 0;
  void add(double error, double tol) {
    max = std::max(max, error);
    if (!(error < tol))
      throw std::runtime_error(std::string{name} + " error " + std::to_string(error) +
                               " exceeds " + std::to_string(tol));
  }
};

void run(bool grasped, std::mt19937& random) {
  problem_t p{motion_fixture::make_problem(EXCAVATOR_URDF, grasped), {}, {}, {}, 0, 0};
  motion_planning_config_t& config = p.fixture.config;
  config.max_iters = 40;
  config.collision_alm_max_iters = 3;
  config.collision_alm_beta_init = 50.0;
  config.collision_alm_beta_increase = 5.0;
  config.tol = 1e-4;
  p.tables = cuda_detail::pack_motion_problem(p.fixture.scene, p.fixture.robot,
                                              p.fixture.attachment, config);
  p.bounds = motion_detail::make_joint_bounds(p.fixture.robot.initial_state.model());
  p.params = cuda_detail::pack_motion_solve_params(config);
  p.dof = p.tables.layout.chain.dof;
  p.keys = static_cast<int>(p.tables.keys.size());
  motion_detail::planning_mode_e const mode =
      grasped ? motion_detail::planning_mode_e::grasped : motion_detail::planning_mode_e::free;

  std::uniform_real_distribution<Scalar> unit(-1.0, 1.0);
  std::vector<segment_t> segments;
  for (int c = 0; c < 4; ++c) {
    segment_t s;
    for (int t = 0; t < steps; ++t) {
      Eigen::VectorXd q = p.fixture.q0 + (p.fixture.q1 - p.fixture.q0) * (t / (steps - 1.0));
      for (int d = 0; d < p.dof; ++d)
        q(d) += 0.05 * unit(random);
      s.path.push_back(q);
    }
    s.q_init = s.path.front();
    s.q_goal = s.path.back();
    KinematicState state = p.fixture.robot.initial_state;
    state.setPositions(p.fixture.q1);
    s.tool_goal = compose(forward_kinematics(state).frameFromLink(p.fixture.tool),
                          p.fixture.robot.link_from_tool);
    s.tool_goal.position += Vector3{0.05, -0.03, 0.02};
    segments.push_back(std::move(s));
  }

  // CPU lanes, recorded transition by transition.
  std::vector<transition_t> transitions;
  std::vector<segment_lane_t> solved;
  for (std::size_t c = 0; c < segments.size(); ++c) {
    segment_lane_t lane = motion_detail::start_segment_lane(segments[c].path, config, mode);
    while (lane.phase != segment_lane_t::phase_e::done) {
      transition_t& t = transitions.emplace_back();
      t.segment = static_cast<int>(c);
      t.before = lane;
      t.eval = evaluate(p, segments[c], motion_detail::segment_lane_path(lane),
                        motion_detail::segment_lane_alm(lane));
      motion_detail::advance_segment_lane(lane, t.eval, config, p.bounds);
      t.after = lane;
    }
    solved.push_back(lane);
  }

  // Each transition from its CPU state, as one device lane.
  int const count = static_cast<int>(transitions.size());
  std::vector<float> initial(count * S * D, 0.f), costs(count), max_violations(count),
      grads(count * S * D, 0.f), violations(count * S * p.keys), duals(count * S * p.keys);
  for (int l = 0; l < count; ++l) {
    transition_t const& t = transitions[l];
    put_path(segments[t.segment].path, p.dof, initial.data() + l * S * D);
    costs[l] = static_cast<float>(t.eval.cost);
    max_violations[l] = static_cast<float>(t.eval.max_collision_violation);
    for (int i = 0; i < steps * p.dof; ++i)
      grads[l * S * D + i] = static_cast<float>(t.eval.grad(i));
    put_violations(p, t.eval, violations.data() + l * S * p.keys);
    put_duals(p, t.before.alm_state, duals.data() + l * S * p.keys);
  }
  motion_layout_t* layout = upload(std::vector<motion_layout_t>{p.tables.layout});
  float* device_initial = upload(initial);
  motion_lane_t* device_lanes = nullptr;
  check(cudaMalloc(&device_lanes, count * sizeof(motion_lane_t)));
  start_kernel<<<(count + 63) / 64, 64>>>(layout, p.params, device_initial, count, device_lanes);
  std::vector<motion_lane_t> lanes = download(device_lanes, count);
  for (int l = 0; l < count; ++l) {
    segment_lane_t const& b = transitions[l].before;
    motion_lane_t& lane = lanes[l];
    lane.phase = static_cast<motion_phase_e>(static_cast<int>(b.phase));
    lane.iter = b.iter;
    lane.iters = b.iters;
    lane.bt = b.bt;
    lane.outer = b.outer;
    lane.converged = b.converged;
    lane.alpha = static_cast<float>(b.alpha);
    lane.momentum_prev = static_cast<float>(b.momentum_prev);
    lane.path_change = static_cast<float>(b.path_change);
    lane.prev_violation = static_cast<float>(b.prev_violation);
    lane.beta = static_cast<float>(b.alm_state.beta);
    lane.grad_dot_dx = static_cast<float>(b.grad_dot_dx);
    lane.metric_norm_sq = static_cast<float>(b.metric_norm_sq);
    lane.eval_y_cost = static_cast<float>(b.eval_y.cost);
    lane.path_cost = static_cast<float>(b.path_eval.cost);
    lane.path_violation = static_cast<float>(b.path_eval.max_collision_violation);
    put_path(b.path, p.dof, lane.path);
    put_path(b.y, p.dof, lane.y);
    put_path(b.path_new, p.dof, lane.path_new);
    for (Eigen::Index t = 0; t < b.natural_grad.rows(); ++t)
      for (int d = 0; d < p.dof; ++d)
        lane.natural_grad[t * p.dof + d] = static_cast<float>(b.natural_grad(t, d));
    for (Eigen::Index i = 0; i < b.eval_y.grad.size(); ++i)
      lane.eval_y_grad[i] = static_cast<float>(b.eval_y.grad(i));
  }
  check(cudaMemcpy(device_lanes, lanes.data(), count * sizeof(motion_lane_t),
                   cudaMemcpyHostToDevice));
  float *device_costs = upload(costs), *device_max = upload(max_violations),
        *device_grads = upload(grads), *device_violations = upload(violations),
        *device_duals = upload(duals);
  advance_kernel<<<(count + 63) / 64, 64>>>(layout, p.params, device_lanes, count, device_costs,
                                            device_max, device_grads, device_violations,
                                            device_duals, p.keys);
  check(cudaGetLastError());
  lanes = download(device_lanes, count);
  std::vector<float> const after_duals = download(device_duals, count * S * p.keys);

  max_error_t path_error{"path"}, scalar_error{"scalar"}, grad_error{"preconditioned gradient"},
      dual_error{"dual"};
  int flips = 0;
  for (int l = 0; l < count; ++l) {
    transition_t const& t = transitions[l];
    segment_lane_t const& a = t.after;
    motion_lane_t const& lane = lanes[l];
    bool const same = static_cast<int>(lane.phase) == static_cast<int>(a.phase) &&
                      lane.bt == a.bt && lane.iter == a.iter && lane.outer == a.outer;
    if (!same) {
      // Only an FP32-scale tie in the sufficient-decrease or restart test.
      segment_lane_t const& b = t.before;
      double const rhs = b.eval_y.cost + b.grad_dot_dx + b.metric_norm_sq / (2.0 * b.alpha);
      double const scale = 1.0 + std::abs(t.eval.cost);
      require(std::min(std::abs(t.eval.cost - rhs), std::abs(t.eval.cost - b.path_eval.cost)) <
              1e-5 * scale);
      ++flips;
      continue;
    }
    for (int i = 0; i < steps * p.dof; ++i) {
      int const step = i / p.dof, d = i % p.dof;
      path_error.add(std::abs(lane.path[i] - a.path[step](d)) / (1 + std::abs(a.path[step](d))), 1e-5);
      path_error.add(std::abs(lane.y[i] - a.y[step](d)) / (1 + std::abs(a.y[step](d))), 1e-5);
      if (!a.path_new[step].size())
        continue;
      path_error.add(std::abs(lane.path_new[i] - a.path_new[step](d)) /
                         (1 + std::abs(a.path_new[step](d))), 1e-5);
    }
    scalar_error.add(std::abs(lane.alpha - a.alpha) / a.alpha, 1e-6);
    scalar_error.add(std::abs(lane.momentum_prev - a.momentum_prev) / a.momentum_prev, 1e-6);
    scalar_error.add(std::abs(lane.beta - a.alm_state.beta) / a.alm_state.beta, 1e-6);
    if (a.natural_grad.size() && t.before.phase == segment_lane_t::phase_e::point) {
      double const scale = 1.0 + a.natural_grad.cwiseAbs().maxCoeff();
      for (int i = 0; i < steps * p.dof; ++i)
        grad_error.add(std::abs(lane.natural_grad[i] - a.natural_grad(i / p.dof, i % p.dof)) /
                           scale, 1e-4);
    }
    if (a.outer != t.before.outer || a.phase == segment_lane_t::phase_e::final) {
      std::vector<float> expected(S * p.keys);
      put_duals(p, a.alm_state, expected.data());
      for (int i = 0; i < steps * p.keys; ++i)
        dual_error.add(std::abs(after_duals[l * S * p.keys + i] - expected[i]) /
                           (1 + std::abs(expected[i])), 1e-4);
    }
  }
  std::printf("%s: %d transitions, %d FP32 ties; max scaled errors: path %.2e, scalars %.2e, "
              "preconditioned gradient %.2e, duals %.2e\n",
              grasped ? "grasped with ALM" : "free", count, flips, path_error.max,
              scalar_error.max, grad_error.max, dual_error.max);

  // Device lanes driven to completion by FP64 evaluations of their paths.
  int const n = static_cast<int>(segments.size());
  std::vector<float> start_paths(n * S * D, 0.f);
  for (int c = 0; c < n; ++c)
    put_path(segments[c].path, p.dof, start_paths.data() + c * S * D);
  float* device_start = upload(start_paths);
  motion_lane_t* loop_lanes = nullptr;
  check(cudaMalloc(&loop_lanes, n * sizeof(motion_lane_t)));
  start_kernel<<<1, 32>>>(layout, p.params, device_start, n, loop_lanes);
  std::vector<float> loop_duals(n * S * p.keys, 0.f), loop_costs(n), loop_max(n),
      loop_grads(n * S * D, 0.f), loop_violations(n * S * p.keys);
  float* device_loop_duals = upload(loop_duals);
  float *device_loop_costs = upload(loop_costs), *device_loop_max = upload(loop_max),
        *device_loop_grads = upload(loop_grads), *device_loop_violations = upload(loop_violations);
  std::vector<motion_lane_t> state;
  for (int round = 0;; ++round) {
    require(round < 100000);
    state = download(loop_lanes, n);
    loop_duals = download(device_loop_duals, n * S * p.keys);
    bool active = false;
    for (int c = 0; c < n; ++c) {
      motion_lane_t const& lane = state[c];
      if (lane.phase == motion_phase_e::done)
        continue;
      active = true;
      float const* requested = lane.phase == motion_phase_e::point   ? lane.y
                               : lane.phase == motion_phase_e::trial ? lane.path_new
                                                                     : lane.path;
      std::vector<Eigen::VectorXd> path(steps, Eigen::VectorXd(p.dof));
      for (int i = 0; i < steps * p.dof; ++i)
        path[i / p.dof](i % p.dof) = requested[i];
      planner_detail::collision_alm_state_t const alm =
          alm_from(p, lane.beta, loop_duals.data() + c * S * p.keys);
      bool const with_alm = p.params.alm_enabled && lane.phase != motion_phase_e::final;
      path_evaluation_t const eval = evaluate(p, segments[c], path, with_alm ? &alm : nullptr);
      loop_costs[c] = static_cast<float>(eval.cost);
      loop_max[c] = static_cast<float>(eval.max_collision_violation);
      for (int i = 0; i < steps * p.dof; ++i)
        loop_grads[c * S * D + i] = static_cast<float>(eval.grad(i));
      put_violations(p, eval, loop_violations.data() + c * S * p.keys);
    }
    if (!active)
      break;
    check(cudaMemcpy(device_loop_costs, loop_costs.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(device_loop_max, loop_max.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(device_loop_grads, loop_grads.data(), loop_grads.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    check(cudaMemcpy(device_loop_violations, loop_violations.data(),
                     loop_violations.size() * sizeof(float), cudaMemcpyHostToDevice));
    advance_kernel<<<1, 32>>>(layout, p.params, loop_lanes, n, device_loop_costs, device_loop_max,
                              device_loop_grads, device_loop_violations, device_loop_duals, p.keys);
    check(cudaGetLastError());
  }
  for (int c = 0; c < n; ++c) {
    segment_lane_t const& cpu = solved[c];
    motion_lane_t const& gpu = state[c];
    double distance = 0;
    for (int i = 0; i < steps * p.dof; ++i)
      distance = std::max(distance, std::abs(gpu.path[i] - cpu.path[i / p.dof](i % p.dof)));
    std::printf("  segment %d: CPU %d iterations, cost %.6g, violation %.3g; GPU %d iterations, "
                "cost %.6g, violation %.3g; max joint difference %.2e\n",
                c, cpu.iters, cpu.path_eval.cost, cpu.path_eval.max_collision_violation,
                gpu.iters, gpu.path_cost, gpu.path_violation, distance);
    require((cpu.path_eval.max_collision_violation <= 0.0) == (gpu.path_violation <= 0.f));
  }
  for (void* pointer : std::initializer_list<void*>{
           layout, device_initial, device_lanes, device_costs, device_max, device_grads,
           device_violations, device_duals, device_start, loop_lanes, device_loop_duals,
           device_loop_costs, device_loop_max, device_loop_grads, device_loop_violations})
    cudaFree(pointer);
}

} // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::puts("no CUDA device; skipping motion lane test");
    return 77;
  }
  std::mt19937 random{29};
  run(false, random);
  run(true, random);
}
