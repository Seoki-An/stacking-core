#pragma once
#include "../../cuda/queries.cuh"
#include "motion_lane.hpp"
#include "motion_path.hpp"

#include <memory>
#include <span>
#include <vector>

namespace stacking_core::cuda_detail {
// Each sample's surviving queries are compacted into this many slots, the
// first motion_support_slots for ground queries. A lane that needs more, or
// whose query fails, is handed back to the CPU.
inline constexpr int motion_query_slots = 96;
inline constexpr int motion_support_slots = 16;

// One problem's place in the batch tables; its key indices and key pair
// ranges are local to it.
struct motion_problem_layout_t {
  int pair_offset = 0, pair_count = 0, key_offset = 0, key_count = 0, moving_offset = 0;
  motion_solve_params_t params;
};

struct motion_batch_t {
  std::vector<motion_layout_t> layouts;
  std::vector<motion_problem_layout_t> problems;
  std::vector<motion_pair_t> pairs;
  std::vector<motion_key_t> keys;
  // Each pair's query, with job 0.
  std::vector<cuda_query_t> queries;
  std::vector<int> moving_view;
};

// One segment to optimize: its problem, initial path (row-major steps x
// dof), ends and grasped terminal tool pose.
struct motion_segment_t {
  int problem = 0, steps = 0;
  float path[motion_max_steps * robot_max_dof] = {};
  float q_init[robot_max_dof] = {}, q_goal[robot_max_dof] = {};
  cuda_pose_t tool_goal;
};

struct motion_segment_outcome_t {
  // The optimized, unwrapped path.
  float path[motion_max_steps * robot_max_dof] = {};
  int iters = 0, converged = 0;
  float path_change = 0;
  // The lane left the device: too many surviving queries, or a failed query.
  int fallback = 0;
};

// One evaluation of a segment's initial path, for tests: cost, largest
// violation and gradient (steps x dof).
struct motion_device_evaluation_t {
  float cost = 0, max_violation = 0;
  std::vector<float> grad;
};

// Device buffers and the round kernels of a batch of segments. A segment's
// jobs, one per sample, follow those of earlier segments in the workspace.
class MotionLaneRunner {
public:
  MotionLaneRunner();
  ~MotionLaneRunner();
  MotionLaneRunner(MotionLaneRunner const&) = delete;
  MotionLaneRunner& operator=(MotionLaneRunner const&) = delete;

  // Optimizes every segment until its final check; returns the rounds run.
  int solve(motion_batch_t const& batch, std::span<motion_segment_t const> segments,
            scene_data_t scene, cuda_body_t* bodies, cudaStream_t stream,
            std::vector<motion_segment_outcome_t>& outcomes);

  std::vector<motion_device_evaluation_t> evaluate(motion_batch_t const& batch,
                                                   std::span<motion_segment_t const> segments,
                                                   scene_data_t scene, cuda_body_t* bodies,
                                                   cudaStream_t stream);

private:
  struct storage_t;
  std::unique_ptr<storage_t> storage_;
};

} // namespace stacking_core::cuda_detail
