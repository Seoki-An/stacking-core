#include "lane.cuh"
#include <stdexcept>

namespace stacking_core::cuda_detail {
namespace {
constexpr unsigned full = 0xffffffffu;

struct augmented_t {
  float objective = 0;
  mat_t<7> grad;
};

// One evaluation buffer of a lane.
struct buffer_t {
  grasp_value_t* value;
  grasp_row_t* rows;
};

__device__ buffer_t buffer(grasp_lanes_t const& lanes, int lane, int b, int row_stride) {
  int const index = 2 * lane + b;
  return {lanes.values + index, lanes.rows + static_cast<long>(index) * row_stride};
}

// Every warp lane takes every 32nd row; all warp lanes get the result.
__device__ augmented_t augmented(buffer_t evaluation, float const* duals, int n, float beta) {
  float active_sq = 0, dual_sq = 0;
  mat_t<7> grad;
  for (int i = threadIdx.x & 31; i < n; i += 32) {
    float const active = fmaxf(0.f, duals[i] + beta * evaluation.rows[i].value);
    active_sq += active * active;
    dual_sq += duals[i] * duals[i];
    grad = grad + evaluation.rows[i].jac * active;
  }
  augmented_t out;
  out.objective = evaluation.value->objective +
                  (warp_sum(active_sq) - warp_sum(dual_sq)) / (2.f * beta);
  for (int k = 0; k < 7; ++k)
    out.grad(k) = evaluation.value->grad(k) + warp_sum(grad(k));
  return out;
}

__device__ bool finite(buffer_t evaluation, int n) {
  bool ok = isfinite(evaluation.value->objective) && isfinite(evaluation.value->score) &&
            finite(evaluation.value->grad);
  for (int i = threadIdx.x & 31; i < n; i += 32)
    ok = ok && isfinite(evaluation.rows[i].value) && finite(evaluation.rows[i].jac);
  return __all_sync(full, ok);
}

__device__ float max_value(buffer_t evaluation, int n) {
  float out = -INFINITY;
  for (int i = threadIdx.x & 31; i < n; i += 32)
    out = fmaxf(out, evaluation.rows[i].value);
  return warp_max(out);
}

// The rotation of the angle-axis vector v.
__device__ cuda_pose_t rotation_pose(vec_t v) {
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

// begin_round of the CPU lane.
__device__ void begin_round(grasp_lane_state_t& lane, float const* duals,
                            grasp_solve_params_t const& p) {
  ++lane.alm_rounds;
  float max_dual = 0.f;
  for (int i = threadIdx.x & 31; i < lane.obstacle_rows; i += 32)
    max_dual = fmaxf(max_dual, duals[i]);
  lane.cull_margin = 2.f * warp_max(max_dual) / lane.beta + 1e-9f;
  lane.radius = p.radius_init;
  lane.hess = mat_t<7, 7>{};
  for (int k = 0; k < 7; ++k)
    lane.hess(k, k) = 1.f;
  lane.iter = 0;
}

// end_round of the CPU lane.
__device__ void end_round(grasp_lane_state_t& lane, buffer_t accepted, float* duals,
                          grasp_solve_params_t const& p) {
  if (!lane.accepted_finite) {
    lane.done = 1;
    return;
  }
  float const max_ineq = max_value(accepted, lane.row_count);
  if (max_ineq <= p.inequality_tol) {
    lane.done = 1;
    return;
  }
  for (int i = threadIdx.x & 31; i < lane.row_count; i += 32)
    duals[i] = fmaxf(0.f, duals[i] + lane.beta * accepted.rows[i].value);
  __syncwarp();
  if (max_ineq > 0.5f * lane.prev_ineq)
    lane.beta *= p.penalty_increase;
  lane.prev_ineq = max_ineq;
  if (++lane.alm_iter >= p.alm_max_iters) {
    lane.done = 1;
    return;
  }
  begin_round(lane, duals, p);
}

// Every warp lane runs the same lane update; warp lane 0 stores it.
__device__ void store(grasp_lanes_t const& lanes, int index, grasp_lane_state_t const& lane) {
  __syncwarp();
  if ((threadIdx.x & 31) == 0)
    lanes.lanes[index] = lane;
}

__global__ void start_kernel(grasp_lanes_t lanes, grasp_solve_params_t p) {
  int const index = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (index >= lanes.count)
    return;
  grasp_lane_state_t lane = lanes.lanes[index];
  float* duals = lanes.duals + static_cast<long>(index) * p.row_stride;
  for (int i = threadIdx.x & 31; i < lane.row_count; i += 32)
    duals[i] = 0.f;
  __syncwarp();
  lane.accepted = 0;
  lane.accepted_finite = finite(buffer(lanes, index, 0, p.row_stride), lane.row_count);
  lane.beta = p.penalty_init;
  lane.prev_ineq = INFINITY;
  lane.alm_iter = lane.alm_rounds = lane.total_iters = 0;
  lane.done = !lane.accepted_finite;
  begin_round(lane, duals, p);
  store(lanes, index, lane);
}

__global__ void propose_kernel(grasp_lanes_t lanes, grasp_solve_params_t p) {
  int const index = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (index >= lanes.count)
    return;
  grasp_lane_state_t lane = lanes.lanes[index];
  if (lane.done)
    return;
  ++lane.total_iters;
  augmented_t const current =
      augmented(buffer(lanes, index, lane.accepted, p.row_stride),
                lanes.duals + static_cast<long>(index) * p.row_stride, lane.row_count, lane.beta);
  lane.current_objective = current.objective;
  lane.current_grad = current.grad;
  step_t<7> const step = tcg(-current.grad, lane.hess, p.subproblem_tol, lane.radius);
  lane.step = step.value;
  lane.boundary = step.boundary;
  // apply_grasp_step: translate in the frame, rotate in the grasp frame.
  lane.trial_frame_from_grasp = compose(
      lane.frame_from_grasp, rotation_pose(vec(step.value(3), step.value(4), step.value(5))));
  for (int k = 0; k < 3; ++k)
    lane.trial_frame_from_grasp.value[k] = lane.frame_from_grasp.value[k] + step.value(k);
  lane.trial_opening = lane.opening + step.value(6);
  store(lanes, index, lane);
}

__global__ void advance_kernel(grasp_lanes_t lanes, grasp_solve_params_t p) {
  int const index = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (index >= lanes.count)
    return;
  grasp_lane_state_t lane = lanes.lanes[index];
  if (lane.done)
    return;
  float* duals = lanes.duals + static_cast<long>(index) * p.row_stride;
  buffer_t const trial = buffer(lanes, index, 1 - lane.accepted, p.row_stride);
  augmented_t const next = augmented(trial, duals, lane.row_count, lane.beta);
  bool const trial_finite = finite(trial, lane.row_count);
  mat_t<7> const& step = lane.step;
  mat_t<7, 7>& hess = lane.hess;
  mat_t<7> const H_step = hess * step;
  float const step_H_step = dot(step, H_step);
  float const model =
      lane.current_objective + dot(lane.current_grad, step) + 0.5f * step_H_step;
  float const predicted = lane.current_objective - model;
  float rho = -INFINITY;
  if (trial_finite && isfinite(predicted) && predicted > 0.f)
    rho = (lane.current_objective - next.objective) / predicted;

  if (rho > p.improvement_tol) {
    // The BFGS update with the rotation block transported along the step.
    mat_t<7, 7> transport;
    for (int k = 0; k < 7; ++k)
      transport(k, k) = 1.f;
    matrix_t const R = rotation(rotation_pose(vec(step(3), step(4), step(5)) * -0.5f));
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
        transport(3 + r, 3 + c) = R(r, c);
    mat_t<7> y;
    for (int i = 0; i < 7; ++i) {
      y(i) = -lane.current_grad(i);
      for (int k = 0; k < 7; ++k)
        y(i) += transport(k, i) * next.grad(k);
    }
    mat_t<7> const y_transported = transport * y;
    mat_t<7> const H_step_transported = transport * H_step;
    float const y_step = dot(y, step);
    if (fabsf(y_step) < 1e-8f || fabsf(step_H_step) < 1e-12f) {
      hess = mat_t<7, 7>{};
      for (int k = 0; k < 7; ++k)
        hess(k, k) = 1.f;
    } else {
      // Explicit loops: NVCC 13.0 drops the transported term when this
      // update is one composite mat_t expression (see math.cuh).
      mat_t<7, 7> updated;
      for (int i = 0; i < 7; ++i)
        for (int j = 0; j < 7; ++j) {
          float sum = 0.f;
          for (int a = 0; a < 7; ++a)
            for (int b = 0; b < 7; ++b)
              sum += transport(i, a) * hess(a, b) * transport(j, b);
          updated(i, j) = sum + y_transported(i) * y_transported(j) / y_step -
                          H_step_transported(i) * H_step_transported(j) / step_H_step;
        }
      hess = updated;
    }
    lane.frame_from_grasp = lane.trial_frame_from_grasp;
    lane.opening = lane.trial_opening;
    lane.accepted = 1 - lane.accepted;
    lane.accepted_finite = trial_finite;
  }

  if (rho < p.gain_ratio_lower)
    lane.radius *= p.radius_reduction;
  else if (rho > p.gain_ratio_upper && lane.boundary)
    lane.radius = fminf(p.radius_expansion * lane.radius, p.radius_max);
  ++lane.iter;
  if (norm(step) < p.step_tol || !lane.accepted_finite || lane.iter >= p.tr_max_iters)
    end_round(lane, buffer(lanes, index, lane.accepted, p.row_stride), duals, p);
  store(lanes, index, lane);
}

template <typename Kernel>
void launch(Kernel kernel, grasp_lanes_t lanes, grasp_solve_params_t params,
            cudaStream_t stream) {
  if (lanes.count == 0)
    return;
  int const warps_per_block = 4;
  kernel<<<(lanes.count + warps_per_block - 1) / warps_per_block, 32 * warps_per_block, 0,
           stream>>>(lanes, params);
  if (cudaError_t error = cudaGetLastError(); error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace

void launch_grasp_start(grasp_lanes_t lanes, grasp_solve_params_t params,
                        cudaStream_t stream) {
  launch(start_kernel, lanes, params, stream);
}

void launch_grasp_propose(grasp_lanes_t lanes, grasp_solve_params_t params,
                          cudaStream_t stream) {
  launch(propose_kernel, lanes, params, stream);
}

void launch_grasp_advance(grasp_lanes_t lanes, grasp_solve_params_t params,
                          cudaStream_t stream) {
  launch(advance_kernel, lanes, params, stream);
}
} // namespace stacking_core::cuda_detail
