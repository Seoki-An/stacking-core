#pragma once

#include <stacking_core/planner/motion.hpp>

#include <memory>
#include <span>
#include <variant>
#include <vector>

namespace stacking_core {

  struct cuda_motion_profile_t {
    // Waves of segments (one per waypoint index) and device rounds over them.
    int waves = 0;
    int rounds = 0;
    // Segments the device handed back to the CPU, and calls the device could
    // not take at all.
    int fallback_segments = 0;
    int cpu_calls = 0;
    double host_seconds = 0.0;
    double device_seconds = 0.0;
    // Parts of host_seconds: starting the calls and packing their device
    // tables, goal IK and path initialization of each wave, uploading each
    // wave's sample jobs, and the FP64 final checks with CPU fallbacks.
    double call_seconds = 0.0;
    double segment_seconds = 0.0;
    double upload_seconds = 0.0;
    double finish_seconds = 0.0;
  };

  // Solves many motion calls with their segment optimizations as GPU lanes in
  // lockstep, in FP32. Goal IK, path initialization and the FP64 final check
  // of every segment stay on the CPU, so results mean what solve_free_motion
  // and solve_grasped_motion return. Calls the device cannot take (geometry
  // other than DSF bodies and DSF or plane obstacles, or segments beyond its
  // fixed sizes) and segments it hands back run on the CPU.
  class CudaMotionSolver {
  public:
    explicit CudaMotionSolver(int device = 0);
    ~CudaMotionSolver();
    CudaMotionSolver(CudaMotionSolver const&) = delete;
    CudaMotionSolver& operator=(CudaMotionSolver const&) = delete;

    // One result per request, in order.
    [[nodiscard]] std::vector<motion_result_t> solve(
      std::span<motion_request_t const> requests,
      cuda_motion_profile_t* profile = nullptr);

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
    friend struct cuda_motion_solver_access_t;
  };

  // Batches the motion calls that threads submit concurrently: a call waits
  // until no new call has arrived for a short moment, then every waiting
  // call is solved as one CudaMotionSolver batch. Lanes are independent, so
  // a call's result does not depend on the calls it is batched with.
  class CudaMotionBatcher {
  public:
    explicit CudaMotionBatcher(int device = 0);
    ~CudaMotionBatcher();
    CudaMotionBatcher(CudaMotionBatcher const&) = delete;
    CudaMotionBatcher& operator=(CudaMotionBatcher const&) = delete;

    [[nodiscard]] motion_result_t solve(motion_request_t request);

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
  };

  // A motion_solver_t for the planner configurations, backed by one
  // CudaMotionBatcher. Planners batch only the calls their threads make at
  // once, so worker counts above the CPU's core count give larger batches.
  [[nodiscard]] motion_solver_t make_cuda_motion_solver(int device = 0);

  // A motion_batch_solver_t backed by one CudaMotionSolver; batches from
  // several threads run one after another.
  [[nodiscard]] motion_batch_solver_t make_cuda_motion_batch_solver(int device = 0);

}  // namespace stacking_core
