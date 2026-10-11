#pragma once
#include <stacking_core/planner/manipulation.hpp>

namespace stacking_core::detail {
  // Where a motion call runs. A null trace records nothing.
  struct motion_site_t {
    MotionTrace* trace = nullptr;
    motion_planner_e planner = motion_planner_e::direct;
    int candidate = 0;
    int handoff = -1;
    int scale = 0;
    // Solves the call instead of the CPU solver when set.
    motion_solver_t const* solver = nullptr;
  };

  // solve_free_motion or solve_grasped_motion, recorded in site.trace.
  [[nodiscard]] motion_result_t solve_motion_at(
    motion_site_t const& site, planning_stage_e stage,
    free_motion_problem_t const& problem, motion_planning_config_t const& config);

  [[nodiscard]] motion_result_t solve_motion_at(
    motion_site_t const& site, planning_stage_e stage,
    grasped_motion_problem_t const& problem, motion_planning_config_t const& config);

  [[nodiscard]] motion_result_t solve_motion_at(
    motion_site_t const& site, planning_stage_e stage, motion_request_t const& request);

  // Records a call solved elsewhere, such as in a batch, in site.trace.
  void record_motion_call(
    motion_site_t const& site, planning_stage_e stage, motion_request_t const& request,
    motion_result_t const& result);
}  // namespace stacking_core::detail
