#include "motion_trace.hpp"

#include <utility>

namespace stacking_core {

  void MotionTrace::add(motion_call_t call) {
    std::lock_guard lock {mutex_};
    calls_.push_back(std::move(call));
  }

  std::vector<motion_call_t> MotionTrace::calls() const {
    std::lock_guard lock {mutex_};
    return calls_;
  }

  namespace detail {
    namespace {

      template <typename Problem, typename Solve>
      motion_result_t solve_at(
        motion_site_t const& site, planning_stage_e stage, Problem const& problem,
        motion_planning_config_t const& config, Solve solve) {
        if (site.trace == nullptr) {
          return solve(problem, config, nullptr);
        }
        motion_profile_t profile;
        motion_result_t result = solve(problem, config, &profile);
        site.trace->add(motion_call_t {
          .planner = site.planner,
          .candidate = site.candidate,
          .handoff = site.handoff,
          .scale = site.scale,
          .stage = stage,
          .problem = problem,
          .config = config,
          .result = result,
          .profile = profile,
        });
        return result;
      }

    }  // namespace

    motion_result_t solve_motion_at(
      motion_site_t const& site, planning_stage_e stage,
      free_motion_problem_t const& problem, motion_planning_config_t const& config) {
      return solve_at(site, stage, problem, config, [](auto const& p, auto const& c, motion_profile_t* profile) {
        return solve_free_motion(p, c, profile);
      });
    }

    motion_result_t solve_motion_at(
      motion_site_t const& site, planning_stage_e stage,
      grasped_motion_problem_t const& problem, motion_planning_config_t const& config) {
      return solve_at(site, stage, problem, config, [](auto const& p, auto const& c, motion_profile_t* profile) {
        return solve_grasped_motion(p, c, profile);
      });
    }

  }  // namespace detail
}  // namespace stacking_core
