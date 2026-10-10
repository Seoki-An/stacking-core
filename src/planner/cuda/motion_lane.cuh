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

__device__ inline void motion_make_trial(motion_lane_t& lane, motion_layout_t const& layout) {
  int const dof = layout.chain.dof, steps = lane.steps;
  float dx[motion_max_steps * robot_max_dof];
  lane.grad_dot_dx = 0.f;
  for (int t = 0; t < steps; ++t)
    for (int d = 0; d < dof; ++d) {
      int const i = t * dof + d;
      lane.path_new[i] = motion_pinned(layout, lane, t)
                             ? lane.y[i]
                             : motion_clamp(layout, d, lane.y[i] - lane.alpha * lane.natural_grad[i]);
      dx[i] = lane.path_new[i] - lane.y[i];
      lane.grad_dot_dx += lane.eval_y_grad[i] * dx[i];
    }
  float norm = 0.f;
  for (int t = 0; t < steps; ++t) {
    float const diagonal = lane.boundary_diag[t] + (t > 0 ? lane.smooth[t - 1] : 0.f) +
                           (t < steps - 1 ? lane.smooth[t] : 0.f);
    for (int d = 0; d < dof; ++d) {
      float const x = dx[t * dof + d];
      norm += diagonal * x * x;
      if (t > 0)
        norm -= lane.smooth[t - 1] * x * dx[(t - 1) * dof + d];
      if (t < steps - 1)
        norm -= lane.smooth[t] * x * dx[(t + 1) * dof + d];
    }
  }
  float const swing = layout.weights.swing_smoothness_scale;
  if (dof > 0 && swing != 1.f)
    for (int t = 0; t + 1 < steps; ++t) {
      float const delta = dx[(t + 1) * dof] - dx[t * dof];
      norm += (swing - 1.f) * lane.smooth[t] * delta * delta;
    }
  lane.metric_norm_sq = norm;
}

__device__ inline void motion_finalize(motion_lane_t& lane, motion_layout_t const& layout) {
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

// The multiplier and penalty update after a round. duals holds the lane's
// (sample, key) multipliers, key_count per sample.
__device__ inline void motion_end_round(motion_lane_t& lane, motion_layout_t const& layout,
                                        motion_solve_params_t const& p,
                                        motion_eval_view_t const& eval, float* duals,
                                        int key_count) {
  if (!p.alm_enabled) {
    motion_finalize(lane, layout);
    return;
  }
  float const violation = lane.path_violation;
  for (int i = 0; i < lane.steps * key_count; ++i)
    duals[i] = fmaxf(0.f, duals[i] + lane.beta * eval.violations[i]);
  if (violation <= p.alm_tol || lane.outer + 1 == p.alm_max_iters) {
    motion_finalize(lane, layout);
    return;
  }
  if (violation > 0.5f * lane.prev_violation) {
    float const next = lane.beta * p.beta_increase;
    if (!isfinite(next)) {
      motion_finalize(lane, layout);
      return;
    }
    lane.beta = next;
  }
  lane.prev_violation = violation;
  ++lane.outer;
  lane.phase = motion_phase_e::round;
}

__device__ inline void motion_accept(motion_lane_t& lane, motion_layout_t const& layout,
                                     motion_solve_params_t const& p,
                                     motion_eval_view_t const& eval, float* duals,
                                     int key_count) {
  int const dof = layout.chain.dof;
  float const momentum_new =
      0.5f * (1.f + sqrtf(1.f + 4.f * lane.momentum_prev * lane.momentum_prev));
  float const beta = (lane.momentum_prev - 1.f) / momentum_new;
  bool const restart = eval.cost > lane.path_cost;
  lane.path_change = 0.f;
  for (int t = 0; t < lane.steps; ++t)
    for (int d = 0; d < dof; ++d) {
      int const i = t * dof + d;
      float const delta = motion_wrapped(layout, d, lane.path_new[i] - lane.path[i]);
      lane.path_change = fmaxf(lane.path_change, fabsf(delta));
      lane.y[i] = motion_pinned(layout, lane, t) || restart
                      ? lane.path_new[i]
                      : motion_clamp(layout, d, lane.path_new[i] + beta * delta);
    }
  lane.momentum_prev = restart ? 1.f : momentum_new;
  for (int i = 0; i < lane.steps * dof; ++i)
    lane.path[i] = lane.path_new[i];
  lane.path_cost = eval.cost;
  lane.path_violation = eval.max_violation;
  ++lane.iters;
  ++lane.iter;
  if (lane.path_change < p.tol) {
    lane.converged = 1;
    motion_end_round(lane, layout, p, eval, duals, key_count);
  } else if (lane.iter == p.max_iters) {
    motion_end_round(lane, layout, p, eval, duals, key_count);
  } else {
    lane.phase = motion_phase_e::point;
  }
}

// advance_segment_lane with the evaluation of motion_lane_path().
__device__ inline void motion_lane_advance(motion_lane_t& lane, motion_layout_t const& layout,
                                           motion_solve_params_t const& p,
                                           motion_eval_view_t const& eval, float* duals,
                                           int key_count) {
  int const dof = layout.chain.dof, steps = lane.steps;
  switch (lane.phase) {
  case motion_phase_e::round:
    for (int i = 0; i < steps * dof; ++i)
      lane.y[i] = lane.path[i];
    lane.momentum_prev = 1.f;
    lane.converged = 0;
    lane.iter = 0;
    lane.path_cost = eval.cost;
    lane.path_violation = eval.max_violation;
    lane.phase = motion_phase_e::point;
    return;
  case motion_phase_e::point:
    lane.eval_y_cost = eval.cost;
    for (int i = 0; i < steps * dof; ++i)
      lane.eval_y_grad[i] = lane.natural_grad[i] = eval.grad[i];
    for (int d = 0; d < dof; ++d) {
      bool const swing = d == 0 && layout.weights.swing_smoothness_scale != 1.f;
      motion_solve(swing ? lane.s_d : lane.a_d, swing ? lane.s_l : lane.a_l, steps,
                   lane.natural_grad + d, dof);
    }
    lane.alpha *= 1.5f;
    lane.bt = 0;
    motion_make_trial(lane, layout);
    lane.phase = motion_phase_e::trial;
    return;
  case motion_phase_e::trial: {
    float const rhs = lane.eval_y_cost + lane.grad_dot_dx + lane.metric_norm_sq / (2.f * lane.alpha);
    if (eval.cost <= rhs + 1e-9f) {
      motion_accept(lane, layout, p, eval, duals, key_count);
      return;
    }
    lane.alpha *= 0.5f;
    if (++lane.bt == motion_bt_max) {
      motion_accept(lane, layout, p, eval, duals, key_count);
      return;
    }
    motion_make_trial(lane, layout);
    return;
  }
  case motion_phase_e::final:
    lane.path_cost = eval.cost;
    lane.path_violation = eval.max_violation;
    lane.phase = motion_phase_e::done;
    return;
  case motion_phase_e::done:
    return;
  }
}
} // namespace stacking_core::cuda_detail
