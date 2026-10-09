#include "../../src/cuda/packing.hpp"
#include "../../src/planner/cuda/lane.cuh"
#include "../../src/planner/grasp/se3.hpp"
#include "grasp_fixture.hpp"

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
using cuda_detail::grasp_lane_state_t;
using cuda_detail::grasp_lanes_t;
using cuda_detail::grasp_row_t;
using cuda_detail::grasp_solve_params_t;
using cuda_detail::grasp_value_t;
using grasp_detail::grasp_evaluation_t;
using grasp_detail::grasp_lane_t;

void require(bool condition,
             std::source_location location = std::source_location::current()) {
  if (!condition)
    throw std::runtime_error("grasp lane test requirement failed at line " +
                             std::to_string(location.line()));
}

void check(cudaError_t error) {
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}

template <typename T> T* upload(std::vector<T> const& values) {
  T* out = nullptr;
  check(cudaMalloc(&out, values.size() * sizeof(T)));
  check(cudaMemcpy(out, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
  return out;
}

template <typename T> std::vector<T> download(T const* values, std::size_t count) {
  std::vector<T> out(count);
  check(cudaMemcpy(out.data(), values, count * sizeof(T), cudaMemcpyDeviceToHost));
  return out;
}

// Host copies of a batch, uploaded and downloaded whole.
struct batch_t {
  std::vector<grasp_lane_state_t> lanes;
  std::vector<grasp_value_t> values;
  std::vector<grasp_row_t> rows;
  std::vector<float> duals;
  grasp_lanes_t device;

  batch_t(std::size_t count, int row_count)
      : lanes(count), values(2 * count), rows(2 * count * row_count),
        duals(count * row_count) {
  }

  void put(std::size_t lane, int b, grasp_evaluation_t const& eval, int row_count) {
    grasp_value_t& value = values[2 * lane + b];
    value.objective = static_cast<float>(eval.objective);
    value.score = static_cast<float>(eval.score);
    for (int k = 0; k < 7; ++k)
      value.grad.v[k] = static_cast<float>(eval.grad(k));
    for (int i = 0; i < row_count; ++i) {
      grasp_row_t& row = rows[(2 * lane + b) * row_count + i];
      row.value = static_cast<float>(eval.c_ineq(i));
      for (int k = 0; k < 7; ++k)
        row.jac.v[k] = static_cast<float>(eval.jac_ineq(i, k));
    }
  }

  void to_device() {
    device = {upload(lanes), upload(values), upload(rows), upload(duals),
              static_cast<int>(lanes.size())};
  }

  void from_device() {
    lanes = download(device.lanes, lanes.size());
    values = download(device.values, values.size());
    rows = download(device.rows, rows.size());
    duals = download(device.duals, duals.size());
    cudaFree(device.lanes);
    cudaFree(device.values);
    cudaFree(device.rows);
    cudaFree(device.duals);
  }
};

grasp_t unpack(cuda_pose_t const& pose, float opening) {
  return grasp_t{
      .frame_from_grasp = pose_t{Vector3{pose.value[0], pose.value[1], pose.value[2]},
                                 Quaternion{pose.value[6], pose.value[3], pose.value[4],
                                            pose.value[5]}.normalized()},
      .opening = opening,
  };
}

Scalar augmented_objective(grasp_evaluation_t const& eval, Eigen::VectorXd const& dual,
                           Scalar beta) {
  Eigen::VectorXd const active = (dual + beta * eval.c_ineq).cwiseMax(0.0);
  return eval.objective + (active.squaredNorm() - dual.squaredNorm()) / (2.0 * beta);
}

struct transition_t {
  grasp_lane_t proposed;
  grasp_t trial;
  grasp_evaluation_t trial_eval;
  grasp_lane_t after;
};

struct max_error_t {
  char const* name;
  double max = 0.0;
  void add(double error, double tol) {
    max = std::max(max, error);
    if (!(error < tol))
      throw std::runtime_error(std::string{name} + " error " + std::to_string(error) +
                               " exceeds " + std::to_string(tol));
  }
};

} // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::puts("no CUDA device; skipping grasp lane test");
    return 77;
  }
  grasp_problem_t const problem = grasp_fixture::problem();
  grasp_generation_config_t config;
  // The tabletop margins of the grasp corpus; the defaults' contact margin
  // is below the clearance margin, which no grasp satisfies.
  config.separate_margin = 0.003;
  config.plane_separate_margin = 0.002;
  config.contact_margin = 0.003;
  config.trust_region.max_iters = 100;
  config.alm.max_iters = 20;
  grasp_detail::grasp_layout_t const layout = grasp_detail::make_grasp_layout(problem);
  auto evaluate = [&](grasp_t const& grasp, Scalar cull_margin) {
    return grasp_detail::evaluate_grasp(problem, config, grasp, layout, cull_margin);
  };

  std::mt19937 random{3};
  std::uniform_real_distribution<Scalar> unit(-1.0, 1.0);
  std::vector<grasp_t> seeds;
  for (int i = 0; i < 6; ++i)
    seeds.push_back(grasp_t{
        .frame_from_grasp = grasp_fixture::rotated(
            {0.02 * unit(random), 0.02 * unit(random), 0.02 * unit(random)},
            0.4 * unit(random), {unit(random), unit(random), unit(random)}),
        .opening = 0.02 * unit(random),
    });

  // CPU solves, recorded transition by transition.
  std::vector<transition_t> transitions;
  std::vector<grasp_lane_t> solved;
  for (grasp_t const& seed : seeds) {
    grasp_lane_t lane = grasp_detail::start_grasp_lane(
        seed, evaluate(seed, grasp_detail::initial_cull_margin()), config);
    while (!lane.done) {
      transition_t& transition = transitions.emplace_back();
      transition.trial = grasp_detail::propose_grasp_step(lane, config);
      transition.proposed = lane;
      transition.trial_eval = evaluate(transition.trial, lane.cull_margin);
      grasp_detail::advance_grasp_lane(lane, transition.trial, transition.trial_eval, config);
      transition.after = lane;
    }
    solved.push_back(lane);
  }
  int const row_count = static_cast<int>(solved.front().eval.c_ineq.size());
  int const obstacle_rows = static_cast<int>(solved.front().eval.obstacle_rows);
  grasp_solve_params_t const params =
      cuda_detail::pack_grasp_solve_params(config, row_count);

  // Each transition from its CPU state, as one device lane.
  batch_t batch(transitions.size(), row_count);
  for (std::size_t l = 0; l < transitions.size(); ++l) {
    grasp_lane_t const& cpu = transitions[l].proposed;
    grasp_lane_state_t& lane = batch.lanes[l];
    lane.row_count = row_count;
    lane.obstacle_rows = obstacle_rows;
    lane.frame_from_grasp = cuda_detail::pack_pose(cpu.grasp.frame_from_grasp);
    lane.opening = static_cast<float>(cpu.grasp.opening);
    lane.accepted = 0;
    lane.accepted_finite = cpu.eval.finite();
    lane.beta = static_cast<float>(cpu.beta_ineq);
    lane.prev_ineq = static_cast<float>(cpu.prev_ineq);
    lane.alm_iter = cpu.alm_iter;
    lane.alm_rounds = cpu.alm_rounds;
    lane.iter = cpu.iter;
    lane.total_iters = cpu.total_iters - 1;
    lane.radius = static_cast<float>(cpu.radius);
    lane.cull_margin = static_cast<float>(cpu.cull_margin);
    for (int k = 0; k < 49; ++k)
      lane.hess.v[k] = static_cast<float>(cpu.hess(k / 7, k % 7));
    batch.put(l, 0, cpu.eval, row_count);
    batch.put(l, 1, transitions[l].trial_eval, row_count);
    for (int i = 0; i < row_count; ++i)
      batch.duals[l * row_count + i] = static_cast<float>(cpu.dual_ineq(i));
  }
  batch.to_device();
  cuda_detail::launch_grasp_propose(batch.device, params, nullptr);
  std::vector<grasp_lane_state_t> const proposed = download(batch.device.lanes, batch.lanes.size());
  // Advance from the CPU proposal, so that the gain ratio pairs the step
  // with the trial that was evaluated.
  std::vector<grasp_lane_state_t> advancing = proposed;
  for (std::size_t l = 0; l < transitions.size(); ++l) {
    grasp_lane_t const& cpu = transitions[l].proposed;
    grasp_lane_state_t& lane = advancing[l];
    lane.trial_frame_from_grasp = cuda_detail::pack_pose(transitions[l].trial.frame_from_grasp);
    lane.trial_opening = static_cast<float>(transitions[l].trial.opening);
    lane.current_objective = static_cast<float>(cpu.current.objective);
    for (int k = 0; k < 7; ++k) {
      lane.step.v[k] = static_cast<float>(cpu.step(k));
      lane.current_grad.v[k] = static_cast<float>(cpu.current.grad(k));
    }
    lane.boundary = cpu.boundary;
  }
  check(cudaMemcpy(batch.device.lanes, advancing.data(),
                   advancing.size() * sizeof(grasp_lane_state_t), cudaMemcpyHostToDevice));
  cuda_detail::launch_grasp_advance(batch.device, params, nullptr);
  check(cudaDeviceSynchronize());
  batch.from_device();

  max_error_t step_error{"step residual"}, hess_error{"Hessian"}, state_error{"state"},
      dual_error{"dual"};
  int decisions = 0, round_ends = 0;
  for (std::size_t l = 0; l < transitions.size(); ++l) {
    transition_t const& t = transitions[l];
    grasp_lane_t const& cpu = t.after;
    grasp_lane_state_t const& gpu = batch.lanes[l];
    // Proposal: the step and the trial grasp.
    grasp_detail::vector7_t step;
    for (int k = 0; k < 7; ++k)
      step(k) = proposed[l].step.v[k];
    // Truncated CG stops early, so FP32 and FP64 steps differ along weak
    // curvature; check what defines a Steihaug step, in FP64.
    {
      grasp_detail::vector7_t const& g = t.proposed.current.grad;
      grasp_detail::matrix7_t const& H = t.proposed.hess;
      Scalar const radius = t.proposed.radius;
      require(step.norm() <= radius * (1.0 + 1e-5));
      require(g.dot(step) + 0.5 * step.dot(H * step) < 0.0);
      if (proposed[l].boundary)
        step_error.add(std::abs(step.norm() - radius) / radius, 1e-5);
      else
        step_error.add((H * step + g).norm() /
                           (g.norm() * std::min(g.norm(), config.trust_region.subproblem_tol)),
                       2.0);
    }
    grasp_t const trial = unpack(proposed[l].trial_frame_from_grasp, proposed[l].trial_opening);
    grasp_t const applied = grasp_detail::apply_grasp_step(t.proposed.grasp, step);
    require((trial.frame_from_grasp.position - applied.frame_from_grasp.position).norm() < 1e-6);
    require(trial.frame_from_grasp.orientation.angularDistance(
                applied.frame_from_grasp.orientation) < 2e-5);
    require(std::abs(trial.opening - applied.opening) < 1e-6);

    // Advance: the gain ratio decides; a decision may flip only near a
    // threshold of the trust region.
    Scalar const predicted = -(t.proposed.current.grad.dot(t.proposed.step) +
                               0.5 * t.proposed.step.dot(t.proposed.hess * t.proposed.step));
    Scalar const rho =
        (t.proposed.current.objective -
         augmented_objective(t.trial_eval, t.proposed.dual_ineq, t.proposed.beta_ineq)) /
        predicted;
    bool const cpu_accepted = cpu.grasp.opening == t.trial.opening &&
                              cpu.grasp.frame_from_grasp.position == t.trial.frame_from_grasp.position;
    bool const gpu_accepted = gpu.accepted == 1;
    bool const same = cpu_accepted == gpu_accepted && std::abs(gpu.radius - cpu.radius) <=
                                                          1e-6 * cpu.radius;
    if (!same) {
      // FP32 rounds the augmented objectives to a few ulps of their
      // magnitude, which bounds how far the gain ratio may move.
      Eigen::VectorXd const active =
          (t.proposed.dual_ineq + t.proposed.beta_ineq * t.trial_eval.c_ineq).cwiseMax(0.0);
      Scalar const scale = 1.0 + std::abs(t.trial_eval.objective) +
                           (active.squaredNorm() + t.proposed.dual_ineq.squaredNorm()) /
                               (2.0 * t.proposed.beta_ineq);
      double const near = std::min({std::abs(rho - config.trust_region.improvement_tol),
                                    std::abs(rho - config.trust_region.gain_ratio_lower),
                                    std::abs(rho - config.trust_region.gain_ratio_upper)});
      require(near < 1e-3 + 16.0 * std::ldexp(1.0, -24) * scale / std::abs(predicted));
      ++decisions;
      continue;
    }
    require(gpu.iter == cpu.iter && gpu.alm_iter == cpu.alm_iter &&
            gpu.alm_rounds == cpu.alm_rounds && gpu.total_iters == cpu.total_iters &&
            gpu.done == cpu.done);
    double hess_norm = 0.0, hess_diff = 0.0;
    for (int k = 0; k < 49; ++k) {
      double const value = cpu.hess(k / 7, k % 7);
      hess_norm += value * value;
      hess_diff += (gpu.hess.v[k] - value) * (gpu.hess.v[k] - value);
    }
    hess_error.add(std::sqrt(hess_diff / hess_norm), 1e-2);
    state_error.add(std::abs(gpu.beta - cpu.beta_ineq) / cpu.beta_ineq, 1e-6);
    if (cpu.alm_rounds != t.proposed.alm_rounds || cpu.done) {
      ++round_ends;
      if (!cpu.done) {
        state_error.add(std::abs(gpu.prev_ineq - cpu.prev_ineq) / (1e-6 + std::abs(cpu.prev_ineq)),
                        1e-3);
        state_error.add(std::abs(gpu.cull_margin - cpu.cull_margin) / cpu.cull_margin, 1e-3);
      }
      Scalar const scale = 1.0 + cpu.dual_ineq.cwiseAbs().maxCoeff();
      for (int i = 0; i < row_count; ++i)
        dual_error.add(std::abs(batch.duals[l * row_count + i] - cpu.dual_ineq(i)) / scale, 1e-4);
    }
  }
  std::printf("%zu transitions (%d round ends, %d threshold flips); max scaled errors: step %.2e, "
              "Hessian %.2e, state %.2e, duals %.2e\n",
              transitions.size(), round_ends, decisions, step_error.max, hess_error.max,
              state_error.max, dual_error.max);
  require(round_ends > static_cast<int>(seeds.size()));

  // Device lanes driven to completion by FP64 evaluations of their trials.
  batch_t loop(seeds.size(), row_count);
  for (std::size_t l = 0; l < seeds.size(); ++l) {
    loop.lanes[l].row_count = row_count;
    loop.lanes[l].obstacle_rows = obstacle_rows;
    loop.lanes[l].frame_from_grasp = cuda_detail::pack_pose(seeds[l].frame_from_grasp);
    loop.lanes[l].opening = static_cast<float>(seeds[l].opening);
    loop.put(l, 0, evaluate(seeds[l], grasp_detail::initial_cull_margin()), row_count);
  }
  loop.to_device();
  cuda_detail::launch_grasp_start(loop.device, params, nullptr);
  for (int round = 0;; ++round) {
    require(round < 10000);
    cuda_detail::launch_grasp_propose(loop.device, params, nullptr);
    loop.lanes = download(loop.device.lanes, loop.lanes.size());
    bool active = false;
    for (std::size_t l = 0; l < seeds.size(); ++l) {
      grasp_lane_state_t const& lane = loop.lanes[l];
      if (lane.done)
        continue;
      active = true;
      int const b = 1 - lane.accepted;
      loop.put(l, b, evaluate(unpack(lane.trial_frame_from_grasp, lane.trial_opening),
                              lane.cull_margin),
               row_count);
      std::size_t const value = 2 * l + b, offset = value * row_count;
      check(cudaMemcpy(loop.device.values + value, &loop.values[value], sizeof(grasp_value_t),
                       cudaMemcpyHostToDevice));
      check(cudaMemcpy(loop.device.rows + offset, &loop.rows[offset],
                       row_count * sizeof(grasp_row_t), cudaMemcpyHostToDevice));
    }
    if (!active)
      break;
    cuda_detail::launch_grasp_advance(loop.device, params, nullptr);
  }
  loop.from_device();
  for (std::size_t l = 0; l < seeds.size(); ++l) {
    grasp_lane_t const& cpu = solved[l];
    grasp_lane_state_t const& gpu = loop.lanes[l];
    grasp_t const grasp = unpack(gpu.frame_from_grasp, gpu.opening);
    grasp_evaluation_t const eval = evaluate(grasp, std::numeric_limits<Scalar>::infinity());
    bool const cpu_feasible = cpu.eval.c_ineq.maxCoeff() <= config.alm.inequality_tol;
    bool const gpu_feasible = eval.c_ineq.maxCoeff() <= config.alm.inequality_tol;
    std::printf("seed %zu: CPU %s objective %.6f in %d iterations; GPU %s objective %.6f in %d "
                "iterations; grasp distance %.2e m, %.2e rad\n",
                l, cpu_feasible ? "feasible" : "infeasible", cpu.eval.objective,
                cpu.total_iters, gpu_feasible ? "feasible" : "infeasible", eval.objective,
                gpu.total_iters,
                (grasp.frame_from_grasp.position - cpu.grasp.frame_from_grasp.position).norm(),
                grasp.frame_from_grasp.orientation.angularDistance(
                    cpu.grasp.frame_from_grasp.orientation));
    require(gpu_feasible == cpu_feasible);
  }
}
