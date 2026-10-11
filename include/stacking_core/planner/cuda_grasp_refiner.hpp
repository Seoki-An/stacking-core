#pragma once

#include <stacking_core/planner/grasp/sampling.hpp>
#include <stacking_core/planner/grasp/simulation.hpp>

#include <memory>
#include <span>
#include <vector>

namespace stacking_core {

  struct cuda_grasp_refinement_profile_t {
    // Lockstep rounds run on the device, including those after the last lane
    // finished before its check.
    int rounds = 0;
    double setup_seconds = 0.0;
    double device_seconds = 0.0;
    // The FP64 CPU evaluation of every final grasp.
    double validation_seconds = 0.0;
  };

  // One problem and the seeds to refine for it.
  struct cuda_grasp_refinement_item_t {
    grasp_sampling_problem_t problem;
    std::vector<grasp_t> seeds;
  };

  // Runs solve_grasp_pose from every seed of every item as GPU lanes in
  // lockstep, in FP32: hand kinematics, culled contact queries, assembly,
  // the cone_admm force term (the only supported force solver), and the
  // trust-region BFGS ALM step all stay on the device. Each final grasp is
  // evaluated on the CPU in FP64, so status, score and contacts mean what
  // they mean for solve_grasp_pose. Gripper and target geometries must be
  // DSF vertex sets and obstacles DSF vertex sets or planes.
  class CudaGraspRefiner {
  public:
    explicit CudaGraspRefiner(int device = 0);
    ~CudaGraspRefiner();
    CudaGraspRefiner(CudaGraspRefiner const&) = delete;
    CudaGraspRefiner& operator=(CudaGraspRefiner const&) = delete;

    // One result list per item, with one result per seed in seed order. A
    // lane does not depend on the others, so batching items changes no
    // result. An invalid problem yields invalid_problem results.
    [[nodiscard]] std::vector<std::vector<grasp_result_t>> refine(
      std::span<cuda_grasp_refinement_item_t const> items,
      grasp_generation_config_t const& config,
      cuda_grasp_refinement_profile_t* profile = nullptr);

    // Runs solve_joint_grasp for every problem as GPU lanes in lockstep, in
    // FP32: the robot kinematics, the pose-space evaluation above, the
    // joint-limit and consistency rows, and the trust-region ALM step stay
    // on the device. The device's force term is the cone_admm force whatever
    // config.force.solver says. Each result is decided by the FP64 CPU
    // evaluation of its final variables with config as given, so it means
    // what solve_joint_grasp returns. Problems have at most two phases and a
    // robot of at most eight degrees of freedom.
    [[nodiscard]] std::vector<joint_grasp_result_t> solve_joint(
      std::span<joint_grasp_problem_t const> problems,
      grasp_generation_config_t const& config,
      cuda_grasp_refinement_profile_t* profile = nullptr);

    // Runs simulate_grasp for every problem as GPU lanes in lockstep, in
    // FP32: hand kinematics, contact queries and the projected Gauss-Seidel
    // step stay on the device. Each result is decided by replaying the last
    // step in FP64 on the CPU from the device's state, so it means what
    // simulate_grasp returns; a problem with more simultaneous contacts than
    // the device holds is simulated on the CPU.
    [[nodiscard]] std::vector<grasp_simulation_result_t> simulate(
      std::span<grasp_simulation_problem_t const> problems,
      grasp_simulation_config_t const& config);

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
    friend struct cuda_grasp_refiner_access_t;
  };

  // A joint_grasp_batch_solver_t backed by one CudaGraspRefiner's
  // solve_joint; batches from several threads run one after another.
  [[nodiscard]] joint_grasp_batch_solver_t make_cuda_joint_grasp_batch_solver(int device = 0);

  // A grasp_simulation_batch_solver_t backed by one CudaGraspRefiner's
  // simulate; batches from several threads run one after another.
  [[nodiscard]] grasp_simulation_batch_solver_t make_cuda_grasp_simulation_batch_solver(
    int device = 0);

}  // namespace stacking_core
