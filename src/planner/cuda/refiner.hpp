#pragma once
#include "../../cuda/queries.cuh"
#include "assembly.hpp"
#include "grasp_force.cuh"
#include "hand.hpp"
#include "joint.hpp"
#include "lane.hpp"

#include <memory>
#include <span>
#include <vector>

namespace stacking_core::cuda_detail {
// One obstacle clearance row: the query of its phase, the hand body slot of
// that phase (closed bodies from 0, open bodies from hand_stride), and its
// margin.
struct grasp_obstacle_row_t {
  int phase = 0, query = 0, hand = 0;
  float margin = 0;
};

// One contact candidate of simulate_grasp: a first-phase query, the hand
// body slot it uses, its contact margin, and the side of the hand geometry's
// target contact role (-1 without one).
struct grasp_simulation_entry_t {
  int query = 0, hand = 0;
  float margin = 0;
  int side = -1;
};

// One problem's place in the batch tables.
struct grasp_problem_layout_t {
  int phases = 0, hand_bodies = 0, target_query = 0;
  int row_count = 0, obstacle_rows = 0;
  // The problem's first phase in the per-phase tables and first row in rows.
  int phase_offset = 0, row_offset = 0;
  // Its simulation candidates in simulation_entries, in the order of
  // evaluate_grasp_dynamics_contacts.
  int simulation_offset = 0, simulation_count = 0;
};

// The fixed device layout of a batch of problems. Every lane has one job per
// phase of its problem; a job's view holds the phase scene, the closed hand,
// and the open copies of the bodies that move with the opening.
struct grasp_batch_t {
  std::vector<grasp_problem_layout_t> problems;
  std::vector<grasp_hand_t> hands;
  std::vector<grasp_assembly_t> assemblies;
  grasp_solve_params_t solve;
  grasp_force_params_t force;
  int force_enabled = 0;
  // Hand body slots per job: closed bodies, then open bodies from hand_stride.
  int hand_stride = 0;
  int query_capacity = 0, support_capacity = 0;
  // Tables per phase of every problem, problem-major. Each phase has
  // query_capacity queries: obstacle rows in CPU order, then in a problem's
  // first phase the target pairs in slot pair order from target_query on.
  // query_margin holds each obstacle query's clearance margin.
  std::vector<cuda_pose_t> phase_from_ref;
  std::vector<int> hand_view;
  std::vector<cuda_query_t> queries;
  std::vector<float> query_margin;
  std::vector<int> query_counts;
  std::vector<grasp_obstacle_row_t> rows;
  std::vector<grasp_simulation_entry_t> simulation_entries;
  // The distinct first geometries (view, geometry) of each phase's queries,
  // hand_key_capacity per phase, and each query's index among them: culling
  // bounds each hand geometry once per job.
  int hand_key_capacity = 0;
  std::vector<int> hand_key_counts;
  std::vector<int> hand_keys;
  std::vector<int> query_hand;
};

struct grasp_lane_outcome_t {
  cuda_pose_t frame_from_grasp;
  float opening = 0;
  int total_iters = 0, alm_rounds = 0;
};

// An evaluation as the device assembled it: [objective, score, grad] and
// every row as [value, jac].
struct grasp_device_evaluation_t {
  float value[9] = {};
  std::vector<float> rows;
};

// A joint evaluation as the device assembled it, in the joint variables:
// objective, score and gradient of the grasp terms, the 7-D rows through the
// grasp map followed by the joint-limit rows, and the consistency rows.
struct joint_device_evaluation_t {
  float objective = 0, score = 0;
  std::vector<float> grad, c_ineq, jac_ineq, c_eq, jac_eq;
};

// simulate_grasp's settings, and the fixed terms of one problem.
struct simulation_params_t {
  int steps = 0, pgs_iters = 0;
  float dt = 0, closing_effort = 0, approach_force = 0, damping = 0, friction = 0,
        error_reduction_ratio = 0, active_impulse_tol = 0, target_margin = 0;
};

struct simulation_problem_t {
  float target[3] = {};
  float opening_lower = 0, opening_upper = 0;
};

// Contacts a simulation step can hold; a lane with more falls back.
inline constexpr int simulation_max_contacts = 128;

// A simulated grasp: its pre-step grasps [x, y, z, qx, qy, qz, qw, opening]
// per step, the velocity entering the last step, and whether it overflowed.
struct simulation_outcome_t {
  std::vector<float> trajectory;
  float velocity[7] = {};
  bool overflow = false;
};

// Device buffers and the round kernels of a batch. lane_problem holds each
// lane's problem; a lane's jobs follow those of earlier lanes. Calls run
// inside workspace_access_t::run on the workspace that holds those jobs.
class GraspLaneRunner {
public:
  GraspLaneRunner();
  ~GraspLaneRunner();
  GraspLaneRunner(GraspLaneRunner const&) = delete;
  GraspLaneRunner& operator=(GraspLaneRunner const&) = delete;

  // Solves every lane from its seed to completion; returns the rounds run.
  int solve(grasp_batch_t const& batch, std::span<int const> lane_problem,
            std::span<cuda_pose_t const> poses, std::span<float const> openings,
            scene_data_t scene, cuda_body_t* bodies, cudaStream_t stream,
            std::vector<grasp_lane_outcome_t>& outcomes);

  // Evaluates each lane's grasp once, as the seed evaluation of solve().
  std::vector<grasp_device_evaluation_t> evaluate(grasp_batch_t const& batch,
                                                  std::span<int const> lane_problem,
                                                  std::span<cuda_pose_t const> poses,
                                                  std::span<float const> openings,
                                                  scene_data_t scene, cuda_body_t* bodies,
                                                  cudaStream_t stream);

  // Solves joint grasps: lane l refines problem lane_problem[l], whose robot
  // side is joints[lane_problem[l]], from variables[l * joint_max_dim, ...).
  int solve_joint(grasp_batch_t const& batch, std::span<int const> lane_problem,
                  std::span<joint_problem_t const> joints, joint_solve_params_t const& params,
                  std::span<float const> variables, scene_data_t scene, cuda_body_t* bodies,
                  cudaStream_t stream, std::vector<joint_lane_outcome_t>& outcomes);

  // Evaluates each lane's starting variables once, as the first evaluation
  // of solve_joint().
  std::vector<joint_device_evaluation_t>
  evaluate_joint(grasp_batch_t const& batch, std::span<int const> lane_problem,
                 std::span<joint_problem_t const> joints, std::span<float const> variables,
                 scene_data_t scene, cuda_body_t* bodies, cudaStream_t stream);

  // Runs simulate_grasp's steps for every lane from its grasp in the first
  // phase of its problem.
  void simulate(grasp_batch_t const& batch, std::span<int const> lane_problem,
                std::span<cuda_pose_t const> poses, std::span<float const> openings,
                std::span<simulation_problem_t const> problems,
                simulation_params_t const& params, scene_data_t scene, cuda_body_t* bodies,
                cudaStream_t stream, std::vector<simulation_outcome_t>& outcomes);

private:
  struct storage_t;
  std::unique_ptr<storage_t> storage_;
};

} // namespace stacking_core::cuda_detail
