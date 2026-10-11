#pragma once

#include <stacking_core/planner/grasp/sampling.hpp>
#include <stacking_core/planner/grasp/simulation.hpp>
#include <stacking_core/planner/motion.hpp>

#include <cstddef>
#include <mutex>
#include <optional>
#include <variant>
#include <vector>

namespace stacking_core {

  enum class planning_stage_e {
    pick_approach,
    pick_retreat,
    transfer,
    handoff_place,
    handoff_retreat,
    handoff_approach,
    handoff_pick,
    place_approach,
    place_retreat,
  };

  enum class motion_planner_e {
    direct,
    inhand,
    regrasp,
  };

  // One motion call made while planning.
  struct motion_call_t {
    // Where it ran: the planner, the candidate (a direct grasp candidate, or a
    // regrasp pick or place leg, which the stage tells apart), the regrasp
    // handoff pose (-1 elsewhere), the approach scale index, and the stage.
    motion_planner_e planner = motion_planner_e::direct;
    int candidate = 0;
    int handoff = -1;
    int scale = 0;
    planning_stage_e stage = planning_stage_e::pick_approach;
    std::variant<free_motion_problem_t, grasped_motion_problem_t> problem;
    motion_planning_config_t config;
    motion_result_t result;
    motion_profile_t profile;
  };

  // Records the motion calls of the planning requests it is passed to.
  // Calls from worker threads are appended as they finish; their location
  // fields identify them.
  class MotionTrace {
  public:
    void add(motion_call_t call);
    [[nodiscard]] std::vector<motion_call_t> calls() const;

  private:
    mutable std::mutex mutex_;
    std::vector<motion_call_t> calls_;
  };

  struct direct_plan_problem_t {
    phase_scene_t pick;
    phase_scene_t place;
    motion_robot_t robot;
    gripper_model_t gripper;

    // Empty means that the direct planner owns pose-space sampling followed by
    // pick/place IK reachability filtering. Supplying candidates is useful
    // when a consumer maintains a grasp cache or applies an
    // application-specific generator.
    std::vector<joint_grasp_candidate_t> grasp_candidates;
  };

  struct inhand_plan_problem_t {
    // The current target pose is determined by robot + attachment. The place
    // phase owns the target model and the obstacle snapshot used for carry and
    // retreat planning, avoiding a second potentially conflicting scene.
    phase_scene_t place;
    motion_robot_t robot;
    attachment_t attachment;
  };

  struct direct_plan_config_t {
    bool joint_grasp_recovery = false;
    bool scene_approach = false;
    Scalar minimum_approach_up_component = 0.5;
    grasp_sampling_config_t grasp_sampling;
    grasp_generation_config_t grasp_generation;
    inverse_kinematics_config_t inverse_kinematics;
    grasp_simulation_config_t grasp_simulation;
    motion_planning_config_t motion;
    // Empty solves each motion call on its planner thread with the CPU solver.
    motion_solver_t motion_solver;
    // Set, the grasp simulations of simulation refinement, and of the
    // pick-and-place fallback grasps, run as one batch through it.
    grasp_simulation_batch_solver_t grasp_simulation_batch_solver;
    // Set, the motion stage runs a batched algorithm: every approach scale
    // of every candidate advances by one motion call per batch, and the
    // result is the one the CPU algorithm returns for the same motion
    // results. motion_solver is then unused.
    motion_batch_solver_t motion_batch_solver;
    // Set, the grasp-recovery joint grasps of the sampled candidates are
    // solved through it in windows that double from one recovery batch, and
    // those of all simulated candidates as one batch; the chosen candidates
    // are those the CPU algorithm chooses for the same recovery results.
    // Empty recovers on planner threads, a few at a time.
    joint_grasp_batch_solver_t joint_grasp_batch_solver;
    bool simulation_refinement = true;
    Vector3 approach_dir_tool = -Vector3::UnitY();
    Scalar approach_distance = 0.1;
    Scalar target_pos_tol = 2e-2;
    Scalar target_rot_tol = 0.17453292519943295;
    int move_steps = 50;
    int grasp_steps = 50;
    int max_candidates = 1;
    // Zero selects the available hardware concurrency. Candidate-internal
    // motion stages remain sequential because each stage depends on the last.
    int worker_count = 0;
  };

  struct inhand_plan_config_t {
    motion_planning_config_t motion;
    // Empty solves each motion call on its planner thread with the CPU solver.
    motion_solver_t motion_solver;
    Vector3 approach_dir_tool = -Vector3::UnitY();
    Scalar approach_distance = 0.1;
    Scalar target_pos_tol = 2e-2;
    Scalar target_rot_tol = 0.17453292519943295;
    int move_steps = 50;
    int grasp_steps = 50;
  };

  struct plan_segment_t {
    planning_stage_e stage = planning_stage_e::transfer;
    motion_mode_e mode = motion_mode_e::free;
    trajectory_t trajectory;
  };

  struct grasp_event_t {
    grasp_event_e event = grasp_event_e::acquire;
    std::size_t segment_index = 0;
    std::size_t sample_index = 0;
    grasp_t grasp;
  };

  struct plan_diagnostic_t {
    std::optional<planning_stage_e> stage;
    planner_failure_t failure;
  };

  struct plan_candidate_t {
    std::vector<plan_segment_t> segments;
    std::vector<grasp_event_t> grasp_events;
    Scalar score = 0.0;
    std::vector<plan_diagnostic_t> diagnostics;
  };

  struct plan_result_t {
    solve_status_e status = solve_status_e::invalid_problem;
    std::vector<plan_candidate_t> candidates;
    std::optional<std::size_t> selected_index;
    planner_failure_t failure;
    planner_timings_t timings;

    [[nodiscard]] plan_candidate_t const* selected_candidate() const noexcept;
  };

  [[nodiscard]] plan_result_t solve_direct(
    direct_plan_problem_t const& problem,
    direct_plan_config_t const& config = {}, MotionTrace* trace = nullptr);

  [[nodiscard]] plan_result_t solve_inhand(
    inhand_plan_problem_t const& problem,
    inhand_plan_config_t const& config = {}, MotionTrace* trace = nullptr);

}  // namespace stacking_core
