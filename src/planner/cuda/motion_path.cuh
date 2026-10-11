#pragma once
#include "../../cuda/math.cuh"
#include "motion_path.hpp"
#include "robot.cuh"

#include <math_constants.h>

namespace stacking_core::cuda_detail {
using motion_vector_t = mat_t<robot_max_dof>;

// The moving bodies of one path sample.
struct motion_sample_t {
  cuda_pose_t pose[motion_max_moving];
  robot_jacobian_t jacobian[motion_max_moving];
};

// Collision terms of one path sample.
struct motion_collision_t {
  float cost = 0;
  motion_vector_t grad;
  // The largest positive feasibility violation and its pair, or -1.
  float max_violation = 0;
  int violation_pair = -1;
};

// Each thread of w runs the forward kinematics and fills every count-th
// moving body.
__device__ inline void motion_sample_kinematics(motion_layout_t const& layout, float const* q,
                                                motion_sample_t& out, warp_lane_t const& w = {}) {
  cuda_pose_t poses[robot_max_links];
  vec_t axes[robot_max_links];
  robot_poses(layout.chain, q, poses, axes);
  for (int m = w.id; m < layout.moving_count; m += w.count) {
    motion_moving_t const& body = layout.moving[m];
    out.pose[m] = compose(poses[body.link], body.link_from_body);
    out.jacobian[m] = robot_body_jacobian(
        robot_link_jacobian(layout.chain, poses, axes, body.link), poses[body.link],
        body.link_from_body);
  }
}

// Whether the carried target is checked at sample t, as add_collision_terms.
__device__ inline bool motion_target_sample(int t, int steps) {
  constexpr int boundary = 3;
  return t >= boundary && (t <= steps - boundary || t == steps - 1);
}

// d gap / d q of a pair: the first body's pose columns through its Jacobian,
// and the second's when it moves too.
__device__ inline motion_vector_t motion_pair_gradient(motion_pair_t const& pair,
                                                       motion_sample_t const& sample,
                                                       float const* d_gap) {
  motion_vector_t out;
  for (int c = 0; c < robot_max_dof; ++c) {
    float sum = 0;
    for (int k = 0; k < 6; ++k) {
      sum += d_gap[k] * sample.jacobian[pair.first_moving](k, c);
      if (pair.second_moving >= 0)
        sum += d_gap[6 + k] * sample.jacobian[pair.second_moving](k, c);
    }
    out(c) = sum;
  }
  return out;
}

// One warp: the clearance penalty of every evaluated pair and the PHR term
// of every key's deepest evaluated pair, at sample t. result(i) is pair i's
// query result, or null when it was not evaluated; duals is null outside the
// ALM. violations[k] receives each key's deepest violation, or -infinity
// when none of its pairs was evaluated. All warp lanes return the sums.
template <typename Result>
__device__ motion_collision_t motion_collision_terms(
    motion_layout_t const& layout, motion_pair_t const* pairs, motion_key_t const* keys,
    int pair_count, int key_count, int t, int steps, motion_sample_t const& sample,
    Result result, float const* duals, float beta, float* violations) {
  unsigned const lane = threadIdx.x & 31;
  motion_weights_t const& w = layout.weights;
  float const dt = 1.f / steps;
  float const weight = dt * w.collision * (duals != nullptr ? 0.1f : 1.f);
  bool const target_sample = motion_target_sample(t, steps);
  auto active = [&](int i) -> cuda_query_result_t const* {
    return !pairs[i].target || target_sample ? result(i) : nullptr;
  };
  motion_collision_t out;
  float max_violation = 0;
  int violation_pair = -1;
  for (int i = lane; i < pair_count; i += 32) {
    cuda_query_result_t const* evaluated = active(i);
    if (evaluated == nullptr)
      continue;
    motion_pair_t const& pair = pairs[i];
    float const gap = evaluated->gap;
    float const penetration = fmaxf(w.collision_margin - gap, 0.f);
    float const clamp = w.collision_penetration_clamp;
    float const pen_grad = clamp > 0.f ? fminf(penetration, clamp) : penetration;
    if (pen_grad > 0.f) {
      out.cost += weight * pen_grad * (penetration - 0.5f * pen_grad);
      out.grad = out.grad - motion_pair_gradient(pair, sample, evaluated->d_gap) * (weight * pen_grad);
    }
    float const violation = pair.feasibility_margin - gap;
    if (violation > max_violation) {
      max_violation = violation;
      violation_pair = i;
    }
  }
  for (int k = lane; k < key_count; k += 32) {
    cuda_query_result_t const* deepest = nullptr;
    int deepest_pair = -1;
    float c = -CUDART_INF_F;
    for (int i = keys[k].begin; i < keys[k].end; ++i) {
      cuda_query_result_t const* evaluated = active(i);
      if (evaluated != nullptr && pairs[i].feasibility_margin - evaluated->gap > c) {
        c = pairs[i].feasibility_margin - evaluated->gap;
        deepest = evaluated;
        deepest_pair = i;
      }
    }
    violations[k] = c;
    if (deepest == nullptr || duals == nullptr)
      continue;
    float const lambda = duals[k];
    float const phr = fmaxf(0.f, lambda + beta * c);
    out.cost += (phr * phr - lambda * lambda) / (2.f * beta);
    if (phr > 0.f)
      out.grad = out.grad - motion_pair_gradient(pairs[deepest_pair], sample, deepest->d_gap) * phr;
  }
  out.cost = warp_sum(out.cost);
  for (int c = 0; c < robot_max_dof; ++c)
    out.grad(c) = warp_sum(out.grad(c));
  // The first pair with the largest violation, as the CPU's strict test.
  float const best = warp_max(max_violation);
  int const candidate = max_violation == best && violation_pair >= 0 ? violation_pair : INT_MAX;
  int first = candidate;
  for (int d = 16; d; d /= 2)
    first = min(first, __shfl_down_sync(0xffffffffu, first, d));
  first = __shfl_sync(0xffffffffu, first, 0);
  out.max_violation = best;
  out.violation_pair = first == INT_MAX ? -1 : first;
  return out;
}

__device__ inline float motion_wrapped(motion_layout_t const& layout, int d, float diff) {
  if (!layout.full_revolution[d])
    return diff;
  constexpr float turn = 2.f * CUDART_PI_F;
  return diff - turn * rintf(diff / turn);
}

// orientation_error: half the skew part of target^-1 * achieved.
__device__ inline vec_t motion_orientation_error(cuda_pose_t const& target,
                                                 cuda_pose_t const& achieved) {
  cuda_pose_t inverse = target;
  for (int k = 3; k < 6; ++k)
    inverse.value[k] = -inverse.value[k];
  for (int k = 0; k < 3; ++k)
    inverse.value[k] = 0.f;
  matrix_t const R = rotation(compose(inverse, achieved));
  return vec(-0.5f * (R(1, 2) - R(2, 1)), 0.5f * (R(0, 2) - R(2, 0)),
             -0.5f * (R(0, 1) - R(1, 0)));
}

// The smoothness, boundary, joint-limit and grasped tool-pose terms of
// evaluate_path for a path of steps samples, row-major steps x dof. grad
// receives their gradient. Each thread of w owns every count-th path
// element and every thread returns the whole cost.
__device__ inline float motion_path_terms(motion_layout_t const& layout, int steps,
                                          float const* path, float const* q_init,
                                          float const* q_goal, cuda_pose_t const& tool_goal,
                                          float* grad, warp_lane_t const& w = {}) {
  motion_weights_t const& weights = layout.weights;
  int const dof = layout.chain.dof;
  float const dt = 1.f / steps;
  float const T_half = fmaxf(1.f, (steps - 1) * 0.5f);
  auto smooth_weight = [&](int t) {
    float const dist = fminf(t, steps - 2 - t);
    return dt * weights.smooth * expf(weights.smooth_boundary_alpha * (1.f - dist / T_half));
  };
  float cost = 0;
  for (int i = w.id; i < steps * dof; i += w.count) {
    int const t = i / dof, d = i % dof;
    float g = 0.f;
    if (t == 0) {
      float const dq = motion_wrapped(layout, d, q_init[d] - path[d]);
      cost += 0.5f * weights.boundary * dq * dq;
      g -= weights.boundary * dq;
    }
    // The smoothness pair (t, t + 1) is costed by its first sample.
    if (t + 1 < steps) {
      float const weight = smooth_weight(t);
      float const dq = motion_wrapped(layout, d, path[i + dof] - path[i]);
      float const weighted = d == 0 ? dq * weights.swing_smoothness_scale : dq;
      cost += 0.5f * weight * dq * weighted;
      g -= weight * weighted;
    }
    if (t > 0) {
      float const weight = smooth_weight(t - 1);
      float const dq = motion_wrapped(layout, d, path[i] - path[i - dof]);
      g += weight * (d == 0 ? dq * weights.swing_smoothness_scale : dq);
    }
    if (!layout.grasped && t == steps - 1) {
      float const dq = motion_wrapped(layout, d, q_goal[d] - path[i]);
      cost += 0.5f * weights.boundary * dq * dq;
      g -= weights.boundary * dq;
    }
    if (isfinite(layout.lower[d]) && isfinite(layout.upper[d])) {
      float const q = path[i];
      float const upper = fmaxf(q - layout.upper[d] + weights.joint_limit_margin, 0.f);
      float const lower = fmaxf(layout.lower[d] + weights.joint_limit_margin - q, 0.f);
      float const violation = upper + lower;
      cost += 0.5f * dt * weights.joint_limit * violation * violation;
      g += dt * weights.joint_limit * (upper - lower);
    }
    grad[i] = g;
  }
  cost = w.sum(cost);
  if (layout.grasped) {
    // Every thread evaluates the tool term; the leader adds its gradient.
    float const* last = path + (steps - 1) * dof;
    cuda_pose_t poses[robot_max_links];
    vec_t axes[robot_max_links];
    robot_poses(layout.chain, last, poses, axes);
    cuda_pose_t const& link = poses[layout.tool_link];
    cuda_pose_t const achieved = compose(link, layout.link_from_tool);
    vec_t const position_error = (position(achieved) - position(tool_goal)) *
                                 weights.grasped_boundary_pos_scale;
    vec_t const rotation_error =
        motion_orientation_error(tool_goal, achieved) * weights.grasped_boundary_rot_scale;
    float error[6];
    for (int k = 0; k < 3; ++k) {
      error[k] = position_error(k);
      error[3 + k] = rotation_error(k);
      cost += 0.5f * weights.boundary * (error[k] * error[k] + error[3 + k] * error[3 + k]);
    }
    w.sync();
    if (w.leader()) {
      robot_jacobian_t const J = robot_body_jacobian(
          robot_link_jacobian(layout.chain, poses, axes, layout.tool_link), link,
          layout.link_from_tool);
      for (int d = 0; d < dof; ++d) {
        float sum = 0;
        for (int k = 0; k < 3; ++k)
          sum += J(k, d) * weights.grasped_boundary_pos_scale * error[k] +
                 J(3 + k, d) * weights.grasped_boundary_rot_scale * error[3 + k];
        grad[(steps - 1) * dof + d] += weights.boundary * sum;
      }
    }
  }
  w.sync();
  return cost;
}
} // namespace stacking_core::cuda_detail
