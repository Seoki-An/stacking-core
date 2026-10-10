#include "joint_lane.cuh"
#include <stdexcept>

namespace stacking_core::cuda_detail {
namespace {
constexpr unsigned full = 0xffffffffu;
constexpr int D = joint_max_dim;
using joint_vector_t = mat_t<D>;
using joint_matrix_t = mat_t<D, D>;

__device__ int phase_offset(int phase, int dof) {
  return phase == 0 ? 0 : dof + 1 + (phase - 1) * dof;
}

__device__ int lane_index() {
  return (blockIdx.x * blockDim.x + threadIdx.x) / 32;
}

__device__ grasp_value_t const& base_value(joint_lanes_t const& L, int index, int b) {
  return L.pose.values[2 * index + b];
}

__device__ grasp_row_t const* base_rows(joint_lanes_t const& L, int index, int b) {
  return L.pose.rows + static_cast<long>(2 * index + b) * L.row_stride;
}

__device__ float* base_duals(joint_lanes_t const& L, int index) {
  return L.pose.duals + static_cast<long>(index) * L.row_stride;
}

// evaluate_joint's robot terms at variables v: the phase-0 grasp and its
// pose Jacobian, and with a second phase its two consistency rows.
__device__ void joint_kinematics(joint_problem_t const& problem, float const* v,
                                 cuda_pose_t& grasp, robot_jacobian_t& grasp_jac, float* eq,
                                 float (*eq_jac)[D]) {
  int const dof = problem.chain.dof;
  cuda_pose_t poses[robot_max_links];
  vec_t axes[robot_max_links];
  robot_poses(problem.chain, v, poses, axes);
  cuda_pose_t const link = poses[problem.grasp_link];
  grasp = compose(link, problem.link_from_grasp);
  grasp_jac = robot_body_jacobian(robot_link_jacobian(problem.chain, poses, axes, problem.grasp_link),
                                  link, problem.link_from_grasp);
  for (int r = 0; r < 2; ++r) {
    eq[r] = 0.f;
    for (int c = 0; c < D; ++c)
      eq_jac[r][c] = 0.f;
  }
  if (problem.phases < 2)
    return;
  float const* q = v + phase_offset(1, dof);
  robot_poses(problem.chain, q, poses, axes);
  cuda_pose_t const extra_link = poses[problem.grasp_link];
  robot_jacobian_t const J = robot_body_jacobian(
      robot_link_jacobian(problem.chain, poses, axes, problem.grasp_link), extra_link,
      problem.link_from_grasp);
  cuda_pose_t const ref_from_extra =
      compose(problem.ref_from_phase, compose(extra_link, problem.link_from_grasp));
  matrix_t const R_ref = rotation(problem.ref_from_phase);
  vec_t const p_err = position(ref_from_extra) - position(grasp);
  matrix_t const R_err = trans(rotation(ref_from_extra)) * rotation(grasp);
  vec_t const R_err_vec = vec(-(R_err(1, 2) - R_err(2, 1)), R_err(0, 2) - R_err(2, 0),
                              -(R_err(0, 1) - R_err(1, 0))) *
                          0.5f;
  eq[0] = 0.5f * dot(p_err, p_err);
  eq[1] = 0.5f * (3.f - (R_err(0, 0) + R_err(1, 1) + R_err(2, 2)));
  int const offset = phase_offset(1, dof);
  for (int c = 0; c < dof; ++c) {
    vec_t const top = vec(grasp_jac(0, c), grasp_jac(1, c), grasp_jac(2, c));
    vec_t const bottom = vec(grasp_jac(3, c), grasp_jac(4, c), grasp_jac(5, c));
    vec_t const extra_top = R_ref * vec(J(0, c), J(1, c), J(2, c));
    vec_t const extra_bottom = vec(J(3, c), J(4, c), J(5, c));
    eq_jac[0][c] = -dot(p_err, top);
    eq_jac[0][offset + c] = dot(p_err, extra_top);
    eq_jac[1][c] = dot(R_err_vec, bottom);
    eq_jac[1][offset + c] = -dot(R_err_vec, extra_bottom);
  }
}

// Writes a lane's grasp at v into its grasp lane so that the next evaluation
// fills buffer b, with the given Jacobian and consistency rows stored in b.
__device__ void set_trial(joint_lanes_t const& L, int index, joint_lane_state_t& lane,
                          float const* v, int b) {
  joint_problem_t const& problem = L.problems[L.lane_problem[index]];
  cuda_pose_t grasp;
  joint_kinematics(problem, v, grasp, lane.grasp_jac[b], lane.eq[b], lane.eq_jac[b]);
  __syncwarp();
  if ((threadIdx.x & 31) == 0) {
    grasp_lane_state_t& pose = L.pose.lanes[index];
    pose.trial_frame_from_grasp = grasp;
    pose.trial_opening = v[problem.chain.dof];
    pose.accepted = 1 - b;
    pose.done = lane.done;
  }
}

// The joint-limit row r of phase p at v: upper rows first, then lower.
__device__ float limit_value(joint_problem_t const& problem, float const* v, int row,
                             float& coefficient, int& variable) {
  int const L = problem.limit_count;
  int const phase = row / (2 * L), k = row % (2 * L);
  joint_limit_t const& limit = problem.limits[k % L];
  variable = phase_offset(phase, problem.chain.dof) + limit.index;
  float const position = limit.coefficient * v[variable] + limit.offset;
  if (k < L) {
    coefficient = limit.coefficient;
    return position - limit.upper;
  }
  coefficient = -limit.coefficient;
  return limit.lower - position;
}

__device__ int limit_rows(joint_problem_t const& problem) {
  return 2 * problem.limit_count * problem.phases;
}

// augmented_value of solve_joint_grasp for buffer b at v; with H, also the
// trust-region model Hessian. Every warp lane gets the result.
__device__ float joint_augmented(joint_lanes_t const& L, int index, joint_lane_state_t const& lane,
                                 int b, float const* v, joint_vector_t& grad, joint_matrix_t* H) {
  joint_problem_t const& problem = L.problems[L.lane_problem[index]];
  grasp_lane_state_t const& pose = L.pose.lanes[index];
  int const dof = problem.chain.dof, dim = problem.phases * dof + 1;
  grasp_value_t const& value = base_value(L, index, b);
  grasp_row_t const* rows = base_rows(L, index, b);
  float const* duals = base_duals(L, index);
  float const beta = lane.beta_ineq;
  // The 7-D rows: active squares, active-weighted Jacobians, and the
  // Gauss-Newton sum over active rows.
  float active_sq = 0.f, dual_sq = 0.f;
  mat_t<7> g;
  mat_t<7, 7> M;
  for (int i = threadIdx.x & 31; i < pose.row_count; i += 32) {
    float const active = fmaxf(0.f, duals[i] + beta * rows[i].value);
    active_sq += active * active;
    dual_sq += duals[i] * duals[i];
    for (int k = 0; k < 7; ++k)
      g(k) += rows[i].jac(k) * active;
    if (H != nullptr && active > 0.f)
      for (int r = 0; r < 7; ++r)
        for (int c = 0; c < 7; ++c)
          M(r, c) += rows[i].jac(r) * rows[i].jac(c);
  }
  float objective = value.objective + (warp_sum(active_sq) - warp_sum(dual_sq)) / (2.f * beta);
  for (int k = 0; k < 7; ++k)
    g(k) = value.grad(k) + warp_sum(g(k));
  if (H != nullptr)
    for (int r = 0; r < 7; ++r)
      for (int c = 0; c < 7; ++c)
        M(r, c) = warp_sum(M(r, c)) * beta;

  // Through the grasp map: phase-0 joints by the grasp Jacobian, opening
  // directly.
  robot_jacobian_t const& G = lane.grasp_jac[b];
  grad = joint_vector_t{};
  for (int c = 0; c < dof; ++c) {
    float sum = 0.f;
    for (int r = 0; r < 6; ++r)
      sum += G(r, c) * g(r);
    grad(c) = sum;
  }
  grad(dof) = g(6);
  if (H != nullptr) {
    *H = joint_matrix_t{};
    for (int i = 0; i <= dof; ++i)
      for (int j = 0; j <= dof; ++j) {
        float sum = 0.f;
        for (int r = 0; r < 7; ++r) {
          float const left = i < dof ? (r < 6 ? G(r, i) : 0.f) : (r == 6 ? 1.f : 0.f);
          if (left == 0.f)
            continue;
          for (int s = 0; s < 7; ++s) {
            float const right = j < dof ? (s < 6 ? G(s, j) : 0.f) : (s == 6 ? 1.f : 0.f);
            sum += left * M(r, s) * right;
          }
        }
        (*H)(i, j) = sum;
      }
  }

  for (int row = 0; row < limit_rows(problem); ++row) {
    float coefficient;
    int variable;
    float const c = limit_value(problem, v, row, coefficient, variable);
    float const lambda = lane.limit_duals[row];
    float const active = fmaxf(0.f, lambda + beta * c);
    objective += (active * active - lambda * lambda) / (2.f * beta);
    grad(variable) += active * coefficient;
    if (H != nullptr && active > 0.f)
      (*H)(variable, variable) += beta * coefficient * coefficient;
  }
  if (problem.phases > 1)
    for (int r = 0; r < 2; ++r) {
      float const c = lane.eq[b][r];
      float const weight = lane.eq_duals[r] + lane.beta_eq * c;
      objective += lane.eq_duals[r] * c + 0.5f * lane.beta_eq * c * c;
      for (int k = 0; k < dim; ++k)
        grad(k) += weight * lane.eq_jac[b][r][k];
      if (H != nullptr)
        for (int i = 0; i < dim; ++i)
          for (int j = 0; j < dim; ++j)
            (*H)(i, j) += lane.beta_eq * lane.eq_jac[b][r][i] * lane.eq_jac[b][r][j];
    }
  if (H != nullptr)
    for (int k = 0; k < D; ++k)
      (*H)(k, k) += k < dim ? 1e-6f : 1.f;
  return objective;
}

__device__ bool joint_finite(joint_lanes_t const& L, int index, joint_lane_state_t const& lane,
                             int b) {
  grasp_value_t const& value = base_value(L, index, b);
  grasp_row_t const* rows = base_rows(L, index, b);
  bool ok = isfinite(value.objective) && isfinite(value.score) && finite(value.grad) &&
            finite(lane.grasp_jac[b]);
  for (int r = 0; r < 2; ++r) {
    ok = ok && isfinite(lane.eq[b][r]);
    for (int k = 0; k < D; ++k)
      ok = ok && isfinite(lane.eq_jac[b][r][k]);
  }
  int const n = L.pose.lanes[index].row_count;
  for (int i = threadIdx.x & 31; i < n; i += 32)
    ok = ok && isfinite(rows[i].value) && finite(rows[i].jac);
  return __all_sync(full, ok);
}

__device__ void begin_round(joint_lanes_t const& L, int index, joint_lane_state_t& lane,
                            joint_solve_params_t const& p) {
  ++lane.alm_rounds;
  float const* duals = base_duals(L, index);
  float max_dual = 0.f;
  for (int i = threadIdx.x & 31; i < L.pose.lanes[index].obstacle_rows; i += 32)
    max_dual = fmaxf(max_dual, duals[i]);
  float const margin = 2.f * warp_max(max_dual) / lane.beta_ineq + 1e-9f;
  __syncwarp();
  if ((threadIdx.x & 31) == 0)
    L.pose.lanes[index].cull_margin = margin;
  lane.radius = p.radius_init;
  lane.iter = 0;
}

// The end of solve_joint_grasp's trust-region loop: stop when feasible,
// else update the multipliers and penalties and begin the next round.
__device__ void end_round(joint_lanes_t const& L, int index, joint_lane_state_t& lane,
                          joint_solve_params_t const& p) {
  if (!lane.accepted_finite) {
    lane.done = 1;
    return;
  }
  joint_problem_t const& problem = L.problems[L.lane_problem[index]];
  int const b = lane.accepted;
  grasp_row_t const* rows = base_rows(L, index, b);
  float* duals = base_duals(L, index);
  int const n = L.pose.lanes[index].row_count;
  float max_ineq = -INFINITY;
  for (int i = threadIdx.x & 31; i < n; i += 32)
    max_ineq = fmaxf(max_ineq, rows[i].value);
  max_ineq = warp_max(max_ineq);
  for (int row = 0; row < limit_rows(problem); ++row) {
    float coefficient;
    int variable;
    max_ineq = fmaxf(max_ineq, limit_value(problem, lane.x, row, coefficient, variable));
  }
  float max_eq = 0.f;
  if (problem.phases > 1)
    max_eq = fmaxf(fabsf(lane.eq[b][0]), fabsf(lane.eq[b][1]));
  if (max_ineq <= p.inequality_tol && max_eq <= p.equality_tol) {
    lane.done = 1;
    return;
  }
  for (int i = threadIdx.x & 31; i < n; i += 32)
    duals[i] = fmaxf(0.f, duals[i] + lane.beta_ineq * rows[i].value);
  __syncwarp();
  for (int row = 0; row < limit_rows(problem); ++row) {
    float coefficient;
    int variable;
    float const c = limit_value(problem, lane.x, row, coefficient, variable);
    lane.limit_duals[row] = fmaxf(0.f, lane.limit_duals[row] + lane.beta_ineq * c);
  }
  if (problem.phases > 1)
    for (int r = 0; r < 2; ++r)
      lane.eq_duals[r] += lane.beta_eq * lane.eq[b][r];
  if (max_ineq > 0.5f * lane.prev_ineq)
    lane.beta_ineq *= p.inequality_penalty_increase;
  if (max_eq > 0.5f * lane.prev_eq)
    lane.beta_eq *= p.equality_penalty_increase;
  lane.prev_ineq = max_ineq;
  lane.prev_eq = max_eq;
  if (++lane.alm_iter >= p.alm_max_iters) {
    lane.done = 1;
    return;
  }
  begin_round(L, index, lane, p);
}

// Every warp lane runs the same update; warp lane 0 stores it and mirrors
// the finished flag into the grasp lane.
__device__ void store(joint_lanes_t const& L, int index, joint_lane_state_t const& lane) {
  __syncwarp();
  if ((threadIdx.x & 31) == 0) {
    L.lanes[index] = lane;
    L.pose.lanes[index].done = lane.done;
  }
}

__global__ void init_kernel(joint_lanes_t L, float const* variables) {
  int const index = lane_index();
  if (index >= L.count)
    return;
  joint_lane_state_t lane;
  for (int k = 0; k < D; ++k)
    lane.x[k] = lane.trial[k] = variables[static_cast<long>(index) * D + k];
  set_trial(L, index, lane, lane.x, 0);
  store(L, index, lane);
}

__global__ void start_kernel(joint_lanes_t L, joint_solve_params_t p) {
  int const index = lane_index();
  if (index >= L.count)
    return;
  joint_lane_state_t lane = L.lanes[index];
  float* duals = base_duals(L, index);
  for (int i = threadIdx.x & 31; i < L.pose.lanes[index].row_count; i += 32)
    duals[i] = 0.f;
  __syncwarp();
  lane.accepted = 0;
  lane.accepted_finite = joint_finite(L, index, lane, 0);
  lane.beta_ineq = p.inequality_penalty_init;
  lane.beta_eq = p.equality_penalty_init;
  lane.prev_ineq = lane.prev_eq = INFINITY;
  lane.alm_iter = lane.alm_rounds = lane.total_iters = 0;
  lane.done = !lane.accepted_finite;
  begin_round(L, index, lane, p);
  store(L, index, lane);
}

__global__ void propose_kernel(joint_lanes_t L, joint_solve_params_t p) {
  int const index = lane_index();
  if (index >= L.count)
    return;
  joint_lane_state_t lane = L.lanes[index];
  if (lane.done)
    return;
  ++lane.total_iters;
  joint_vector_t grad;
  joint_matrix_t H;
  lane.current_objective = joint_augmented(L, index, lane, lane.accepted, lane.x, grad, &H);
  step_t<D> const step = tcg(-grad, H, p.subproblem_tol, lane.radius);
  float step_H_step = 0.f, grad_step = 0.f;
  for (int i = 0; i < D; ++i) {
    float row = 0.f;
    for (int j = 0; j < D; ++j)
      row += H(i, j) * step.value(j);
    step_H_step += step.value(i) * row;
    grad_step += grad(i) * step.value(i);
  }
  lane.predicted = -(grad_step + 0.5f * step_H_step);
  for (int k = 0; k < D; ++k) {
    lane.step[k] = step.value(k);
    lane.trial[k] = lane.x[k] + step.value(k);
  }
  lane.boundary = step.boundary;
  set_trial(L, index, lane, lane.trial, 1 - lane.accepted);
  store(L, index, lane);
}

__global__ void advance_kernel(joint_lanes_t L, joint_solve_params_t p) {
  int const index = lane_index();
  if (index >= L.count)
    return;
  joint_lane_state_t lane = L.lanes[index];
  if (lane.done)
    return;
  int const t = 1 - lane.accepted;
  joint_vector_t grad;
  float const next = joint_augmented(L, index, lane, t, lane.trial, grad, nullptr);
  bool const trial_finite = joint_finite(L, index, lane, t);
  float rho = -INFINITY;
  if (trial_finite && isfinite(lane.predicted) && lane.predicted > 0.f)
    rho = (lane.current_objective - next) / lane.predicted;
  if (rho > p.improvement_tol) {
    for (int k = 0; k < D; ++k)
      lane.x[k] = lane.trial[k];
    lane.accepted = t;
    lane.accepted_finite = trial_finite;
  }
  if (rho < p.gain_ratio_lower)
    lane.radius *= p.radius_reduction;
  else if (rho > p.gain_ratio_upper && lane.boundary)
    lane.radius = fminf(p.radius_expansion * lane.radius, p.radius_max);
  ++lane.iter;
  float step_sq = 0.f;
  for (int k = 0; k < D; ++k)
    step_sq += lane.step[k] * lane.step[k];
  if (sqrtf(step_sq) < p.step_tol || !lane.accepted_finite || lane.iter >= p.tr_max_iters)
    end_round(L, index, lane, p);
  store(L, index, lane);
}

template <typename Kernel, typename Argument>
void launch(Kernel kernel, joint_lanes_t lanes, Argument argument, cudaStream_t stream) {
  if (lanes.count == 0)
    return;
  int const warps_per_block = 4;
  kernel<<<(lanes.count + warps_per_block - 1) / warps_per_block, 32 * warps_per_block, 0,
           stream>>>(lanes, argument);
  if (cudaError_t error = cudaGetLastError(); error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace

void launch_joint_init(joint_lanes_t lanes, float const* variables, cudaStream_t stream) {
  launch(init_kernel, lanes, variables, stream);
}

void launch_joint_start(joint_lanes_t lanes, joint_solve_params_t params, cudaStream_t stream) {
  launch(start_kernel, lanes, params, stream);
}

void launch_joint_propose(joint_lanes_t lanes, joint_solve_params_t params,
                          cudaStream_t stream) {
  launch(propose_kernel, lanes, params, stream);
}

void launch_joint_advance(joint_lanes_t lanes, joint_solve_params_t params,
                          cudaStream_t stream) {
  launch(advance_kernel, lanes, params, stream);
}
} // namespace stacking_core::cuda_detail
