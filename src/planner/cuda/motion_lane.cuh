#pragma once
#include "motion_lane.hpp"
#include "motion_path.cuh"

namespace stacking_core::cuda_detail {
inline constexpr int motion_bt_max = 20;

enum class motion_phase_e : int { round, point, trial, final, done };

// The FP32 counterpart of motion_detail::segment_lane_t. Paths are row-major
// steps x dof.
struct motion_lane_t {
  int steps = 0, iter = 0, iters = 0, bt = 0, outer = 0, converged = 0;
  motion_phase_e phase = motion_phase_e::round;
  float alpha = 0, momentum_prev = 1, path_change = 0, prev_violation = 0, beta = 0;
  // The pending trial's first-order change and metric norm.
  float grad_dot_dx = 0, metric_norm_sq = 0;
  float eval_y_cost = 0, path_cost = 0, path_violation = 0;
  float smooth[motion_max_steps] = {}, boundary_diag[motion_max_steps] = {};
  // Tridiagonal LDL^T factors of the smoothness metric and its swing form.
  float a_d[motion_max_steps] = {}, a_l[motion_max_steps] = {};
  float s_d[motion_max_steps] = {}, s_l[motion_max_steps] = {};
  float path[motion_max_steps * robot_max_dof] = {};
  float y[motion_max_steps * robot_max_dof] = {};
  float path_new[motion_max_steps * robot_max_dof] = {};
  float natural_grad[motion_max_steps * robot_max_dof] = {};
  float eval_y_grad[motion_max_steps * robot_max_dof] = {};
};

// One evaluation of a lane's requested path: its cost, gradient, largest
// violation, and each (sample, key) violation, -infinity for a key without
// an evaluated pair.
struct motion_eval_view_t {
  float cost = 0;
  float const* grad = nullptr;
  float max_violation = 0;
  float const* violations = nullptr;
};

__device__ inline void motion_factor(float const* diag, float const* off, int n, float* d,
                                     float* l) {
  d[0] = diag[0];
  for (int i = 0; i + 1 < n; ++i) {
    l[i] = off[i] / d[i];
    d[i + 1] = diag[i + 1] - l[i] * l[i] * d[i];
  }
}

// Solves L D L^T x = b in place for x[i * stride].
__device__ inline void motion_solve(float const* d, float const* l, int n, float* x,
                                    int stride) {
  for (int i = 1; i < n; ++i)
    x[i * stride] -= l[i - 1] * x[(i - 1) * stride];
  for (int i = 0; i < n; ++i)
    x[i * stride] /= d[i];
  for (int i = n - 2; i >= 0; --i)
    x[i * stride] -= l[i] * x[(i + 1) * stride];
}

__device__ inline float motion_clamp(motion_layout_t const& layout, int d, float value) {
  return fmaxf(fminf(value, layout.upper[d]), layout.lower[d]);
}

__device__ inline bool motion_pinned(motion_layout_t const& layout, motion_lane_t const& lane,
                                     int t) {
  return t == 0 || (!layout.grasped && t == lane.steps - 1);
}

// start_segment_lane from an initial path.
__device__ inline void motion_lane_start(motion_lane_t& lane, motion_layout_t const& layout,
                                         motion_solve_params_t const& p, int steps,
                                         float const* path) {
  motion_weights_t const& w = layout.weights;
  int const dof = layout.chain.dof;
  lane = motion_lane_t{};
  lane.steps = steps;
  float const dt = 1.f / steps;
  float const T_half = fmaxf(1.f, (steps - 1) * 0.5f);
  for (int i = 0; i + 1 < steps; ++i)
    lane.smooth[i] = dt * w.smooth *
                     expf(w.smooth_boundary_alpha * (1.f - fminf(i, steps - 2 - i) / T_half));
  float const goal_scale = fmaxf(w.grasped_boundary_pos_scale * w.grasped_boundary_pos_scale,
                                 w.grasped_boundary_rot_scale * w.grasped_boundary_rot_scale);
  lane.boundary_diag[0] = w.boundary;
  lane.boundary_diag[steps - 1] = w.boundary * (layout.grasped ? goal_scale : 1.f);
  float diag[motion_max_steps], off[motion_max_steps], swing_diag[motion_max_steps],
      swing_off[motion_max_steps];
  for (int t = 0; t < steps; ++t) {
    diag[t] = lane.boundary_diag[t] + (t > 0 ? lane.smooth[t - 1] : 0.f) +
              (t < steps - 1 ? lane.smooth[t] : 0.f);
    swing_diag[t] = lane.boundary_diag[t] +
                    (t > 0 ? w.swing_smoothness_scale * lane.smooth[t - 1] : 0.f) +
                    (t < steps - 1 ? w.swing_smoothness_scale * lane.smooth[t] : 0.f);
  }
  for (int t = 0; t + 1 < steps; ++t) {
    off[t] = -lane.smooth[t];
    swing_off[t] = -w.swing_smoothness_scale * lane.smooth[t];
  }
  motion_factor(diag, off, steps, lane.a_d, lane.a_l);
  motion_factor(swing_diag, swing_off, steps, lane.s_d, lane.s_l);
  for (int i = 0; i < steps * dof; ++i)
    lane.path[i] = lane.y[i] = path[i];
  lane.alpha = p.step_size;
  lane.path_change = INFINITY;
  lane.prev_violation = INFINITY;
  lane.beta = p.beta_init;
  lane.phase = motion_phase_e::round;
}

// The path the lane needs evaluated next.
__device__ inline float const* motion_lane_path(motion_lane_t const& lane) {
  return lane.phase == motion_phase_e::point   ? lane.y
         : lane.phase == motion_phase_e::trial ? lane.path_new
                                               : lane.path;
}

// Whether that evaluation uses the round's multipliers.
__device__ inline bool motion_lane_alm(motion_lane_t const& lane,
                                       motion_solve_params_t const& p) {
  return p.alm_enabled && lane.phase != motion_phase_e::final;
}

// The functions below take the threads w that share the lane: each owns
// every count-th path element, scalar state is read before any thread
// writes it and is written by the leader, and every function returns with
// the lane's state synced across w.

__device__ inline void motion_make_trial(motion_lane_t& lane, motion_layout_t const& layout,
                                         warp_lane_t const& w = {}) {
  int const dof = layout.chain.dof, steps = lane.steps;
  float const alpha = lane.alpha;
  float grad_dot_dx = 0.f;
  for (int i = w.id; i < steps * dof; i += w.count) {
    int const t = i / dof, d = i % dof;
    lane.path_new[i] = motion_pinned(layout, lane, t)
                           ? lane.y[i]
                           : motion_clamp(layout, d, lane.y[i] - alpha * lane.natural_grad[i]);
    grad_dot_dx += lane.eval_y_grad[i] * (lane.path_new[i] - lane.y[i]);
  }
  w.sync();
  auto dx = [&](int i) { return lane.path_new[i] - lane.y[i]; };
  float norm = 0.f;
  for (int i = w.id; i < steps * dof; i += w.count) {
    int const t = i / dof;
    float const diagonal = lane.boundary_diag[t] + (t > 0 ? lane.smooth[t - 1] : 0.f) +
                           (t < steps - 1 ? lane.smooth[t] : 0.f);
    float const x = dx(i);
    norm += diagonal * x * x;
    if (t > 0)
      norm -= lane.smooth[t - 1] * x * dx(i - dof);
    if (t < steps - 1)
      norm -= lane.smooth[t] * x * dx(i + dof);
  }
  float const swing = layout.weights.swing_smoothness_scale;
  if (dof > 0 && swing != 1.f)
    for (int t = w.id; t + 1 < steps; t += w.count) {
      float const delta = dx((t + 1) * dof) - dx(t * dof);
      norm += (swing - 1.f) * lane.smooth[t] * delta * delta;
    }
  grad_dot_dx = w.sum(grad_dot_dx);
  norm = w.sum(norm);
  if (w.leader()) {
    lane.grad_dot_dx = grad_dot_dx;
    lane.metric_norm_sq = norm;
  }
  w.sync();
}

__device__ inline void motion_finalize(motion_lane_t& lane, motion_layout_t const& layout,
                                       warp_lane_t const& w = {}) {
  // The whole-sample clamp makes each column's unwrap depend on the
  // previous columns: the leader runs it in order.
  if (w.leader()) {
    int const dof = layout.chain.dof;
    constexpr float turn = 2.f * CUDART_PI_F;
    for (int d = 0; d < dof; ++d) {
      if (!layout.full_revolution[d])
        continue;
      for (int t = 1; t < lane.steps; ++t) {
        float const prev = lane.path[(t - 1) * dof + d];
        float const diff = lane.path[t * dof + d] - prev;
        lane.path[t * dof + d] = prev + diff - turn * rintf(diff / turn);
        // Like the CPU, the whole sample is clamped.
        for (int j = 0; j < dof; ++j)
          lane.path[t * dof + j] = motion_clamp(layout, j, lane.path[t * dof + j]);
      }
    }
    lane.phase = motion_phase_e::final;
  }
  w.sync();
}

// The multiplier and penalty update after a round. duals holds the lane's
// (sample, key) multipliers, key_count per sample.
__device__ inline void motion_end_round(motion_lane_t& lane, motion_layout_t const& layout,
                                        motion_solve_params_t const& p,
                                        motion_eval_view_t const& eval, float* duals,
                                        int key_count, warp_lane_t const& w = {}) {
  if (!p.alm_enabled) {
    motion_finalize(lane, layout, w);
    return;
  }
  float const violation = lane.path_violation, beta = lane.beta;
  for (int i = w.id; i < lane.steps * key_count; i += w.count)
    duals[i] = fmaxf(0.f, duals[i] + beta * eval.violations[i]);
  w.sync();
  if (violation <= p.alm_tol || lane.outer + 1 == p.alm_max_iters) {
    motion_finalize(lane, layout, w);
    return;
  }
  float next_beta = beta;
  if (violation > 0.5f * lane.prev_violation) {
    next_beta = beta * p.beta_increase;
    if (!isfinite(next_beta)) {
      motion_finalize(lane, layout, w);
      return;
    }
  }
  w.sync();
  if (w.leader()) {
    lane.beta = next_beta;
    lane.prev_violation = violation;
    ++lane.outer;
    lane.phase = motion_phase_e::round;
  }
  w.sync();
}

__device__ inline void motion_accept(motion_lane_t& lane, motion_layout_t const& layout,
                                     motion_solve_params_t const& p,
                                     motion_eval_view_t const& eval, float* duals,
                                     int key_count, warp_lane_t const& w = {}) {
  int const dof = layout.chain.dof;
  float const momentum_prev = lane.momentum_prev;
  float const momentum_new = 0.5f * (1.f + sqrtf(1.f + 4.f * momentum_prev * momentum_prev));
  float const beta = (momentum_prev - 1.f) / momentum_new;
  bool const restart = eval.cost > lane.path_cost;
  int const iter = lane.iter + 1;
  float path_change = 0.f;
  for (int i = w.id; i < lane.steps * dof; i += w.count) {
    int const t = i / dof, d = i % dof;
    float const delta = motion_wrapped(layout, d, lane.path_new[i] - lane.path[i]);
    path_change = fmaxf(path_change, fabsf(delta));
    lane.y[i] = motion_pinned(layout, lane, t) || restart
                    ? lane.path_new[i]
                    : motion_clamp(layout, d, lane.path_new[i] + beta * delta);
    lane.path[i] = lane.path_new[i];
  }
  path_change = w.max(path_change);
  w.sync();
  bool const converged = path_change < p.tol;
  if (w.leader()) {
    lane.path_change = path_change;
    lane.momentum_prev = restart ? 1.f : momentum_new;
    lane.path_cost = eval.cost;
    lane.path_violation = eval.max_violation;
    ++lane.iters;
    lane.iter = iter;
    if (converged)
      lane.converged = 1;
    else if (iter != p.max_iters)
      lane.phase = motion_phase_e::point;
  }
  w.sync();
  if (converged || iter == p.max_iters)
    motion_end_round(lane, layout, p, eval, duals, key_count, w);
}

// The lane's step when the evaluation of motion_lane_path() failed, as an
// FP32 contact query may: a failed trial is a rejected step, and a failed
// extrapolated point restarts the momentum at the accepted path. Returns
// false when the lane cannot continue: its round start failed, or a restart
// or its backtracking budget has nothing left to try.
__device__ inline bool motion_lane_failed(motion_lane_t& lane, motion_layout_t const& layout,
                                          warp_lane_t const& w = {}) {
  int const n = lane.steps * layout.chain.dof;
  switch (lane.phase) {
  case motion_phase_e::point: {
    float moved = 0.f;
    for (int i = w.id; i < n; i += w.count)
      moved += lane.y[i] != lane.path[i] ? 1.f : 0.f;
    if (w.sum(moved) == 0.f)
      return false;
    for (int i = w.id; i < n; i += w.count)
      lane.y[i] = lane.path[i];
    if (w.leader())
      lane.momentum_prev = 1.f;
    w.sync();
    return true;
  }
  case motion_phase_e::trial: {
    float const alpha = 0.5f * lane.alpha;
    int const bt = lane.bt + 1;
    w.sync();
    if (w.leader()) {
      lane.alpha = alpha;
      lane.bt = bt;
    }
    w.sync();
    if (bt == motion_bt_max)
      return false;
    motion_make_trial(lane, layout, w);
    return true;
  }
  default:
    return false;
  }
}

// advance_segment_lane with the evaluation of motion_lane_path().
__device__ inline void motion_lane_advance(motion_lane_t& lane, motion_layout_t const& layout,
                                           motion_solve_params_t const& p,
                                           motion_eval_view_t const& eval, float* duals,
                                           int key_count, warp_lane_t const& w = {}) {
  int const dof = layout.chain.dof, steps = lane.steps;
  switch (lane.phase) {
  case motion_phase_e::round:
    for (int i = w.id; i < steps * dof; i += w.count)
      lane.y[i] = lane.path[i];
    w.sync();
    if (w.leader()) {
      lane.momentum_prev = 1.f;
      lane.converged = 0;
      lane.iter = 0;
      lane.path_cost = eval.cost;
      lane.path_violation = eval.max_violation;
      lane.phase = motion_phase_e::point;
    }
    w.sync();
    return;
  case motion_phase_e::point: {
    for (int i = w.id; i < steps * dof; i += w.count)
      lane.eval_y_grad[i] = lane.natural_grad[i] = eval.grad[i];
    w.sync();
    for (int d = w.id; d < dof; d += w.count) {
      bool const swing = d == 0 && layout.weights.swing_smoothness_scale != 1.f;
      motion_solve(swing ? lane.s_d : lane.a_d, swing ? lane.s_l : lane.a_l, steps,
                   lane.natural_grad + d, dof);
    }
    float const alpha = 1.5f * lane.alpha;
    w.sync();
    if (w.leader()) {
      lane.eval_y_cost = eval.cost;
      lane.alpha = alpha;
      lane.bt = 0;
    }
    w.sync();
    motion_make_trial(lane, layout, w);
    if (w.leader())
      lane.phase = motion_phase_e::trial;
    w.sync();
    return;
  }
  case motion_phase_e::trial: {
    float const rhs =
        lane.eval_y_cost + lane.grad_dot_dx + lane.metric_norm_sq / (2.f * lane.alpha);
    if (eval.cost <= rhs + 1e-9f) {
      motion_accept(lane, layout, p, eval, duals, key_count, w);
      return;
    }
    float const alpha = 0.5f * lane.alpha;
    int const bt = lane.bt + 1;
    w.sync();
    if (w.leader()) {
      lane.alpha = alpha;
      lane.bt = bt;
    }
    w.sync();
    if (bt == motion_bt_max) {
      motion_accept(lane, layout, p, eval, duals, key_count, w);
      return;
    }
    motion_make_trial(lane, layout, w);
    return;
  }
  case motion_phase_e::final:
    w.sync();
    if (w.leader()) {
      lane.path_cost = eval.cost;
      lane.path_violation = eval.max_violation;
      lane.phase = motion_phase_e::done;
    }
    w.sync();
    return;
  case motion_phase_e::done:
    return;
  }
}
} // namespace stacking_core::cuda_detail
