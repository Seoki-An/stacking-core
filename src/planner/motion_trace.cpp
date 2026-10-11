#include "motion_trace.hpp"

#include <utility>
#include <variant>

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
        motion_planning_config_t const& config, Solve cpu_solve) {
        auto solve = [&](motion_profile_t* profile) {
          if (site.solver != nullptr && *site.solver) {
            return (*site.solver)(problem, config);
          }
          return cpu_solve(problem, config, profile);
        };
        if (site.trace == nullptr) {
          return solve(nullptr);
        }
        motion_profile_t profile;
        motion_result_t result = solve(&profile);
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

    motion_result_t solve_motion_at(
      motion_site_t const& site, planning_stage_e stage, motion_request_t const& request) {
      return std::visit(
        [&](auto const& problem) { return solve_motion_at(site, stage, problem, request.config); },
        request.problem);
    }

    void record_motion_call(
      motion_site_t const& site, planning_stage_e stage, motion_request_t const& request,
      motion_result_t const& result) {
      if (site.trace == nullptr) {
        return;
      }
      site.trace->add(motion_call_t {
        .planner = site.planner,
        .candidate = site.candidate,
        .handoff = site.handoff,
        .scale = site.scale,
        .stage = stage,
        .problem = request.problem,
        .config = request.config,
        .result = result,
        .profile = {},
      });
    }

  }  // namespace detail
}  // namespace stacking_core
