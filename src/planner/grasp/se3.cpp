#include "se3.hpp"

#include <stacking_core/optimization/truncated_conjugate_gradient.hpp>

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>

namespace stacking_core {
  namespace grasp_detail {
    namespace {

      augmented_value_t augmented_value(
        grasp_evaluation_t const& eval, Eigen::VectorXd const& dual_ineq,
        Eigen::VectorXd const& dual_eq, Scalar beta_ineq, Scalar beta_eq) {
        Eigen::VectorXd const active =
          (dual_ineq + beta_ineq * eval.c_ineq).cwiseMax(0.0);
        return augmented_value_t {
          .objective = eval.objective +
            (active.squaredNorm() - dual_ineq.squaredNorm()) /
              (2.0 * beta_ineq) +
            dual_eq.dot(eval.c_eq) + 0.5 * beta_eq * eval.c_eq.squaredNorm(),
          .grad = eval.grad + eval.jac_ineq.transpose() * active +
            eval.jac_eq.transpose() * dual_eq +
            beta_eq * eval.jac_eq.transpose() * eval.c_eq,
        };
      }

      // Margin under which culled obstacle rows stay exact; see
      // evaluate_grasp.
      Scalar cull_margin(
        Eigen::VectorXd const& dual_ineq, Eigen::Index obstacle_rows,
        Scalar beta_ineq) {
        Scalar const max_dual =
          obstacle_rows == 0 ? 0.0 : dual_ineq.head(obstacle_rows).maxCoeff();
        return 2.0 * max_dual / beta_ineq + 1e-9;
      }

      Scalar max_inequality(Eigen::VectorXd const& values) {
        return values.size() == 0 ? -std::numeric_limits<Scalar>::infinity()
                                  : values.maxCoeff();
      }

      Scalar max_equality(Eigen::VectorXd const& values) {
        return values.size() == 0 ? 0.0 : values.cwiseAbs().maxCoeff();
      }

      bool feasible(
        grasp_evaluation_t const& eval, grasp_alm_config_t const& config) {
        return eval.finite() &&
          max_inequality(eval.c_ineq) <= config.inequality_tol &&
          max_equality(eval.c_eq) <= config.equality_tol;
      }

      planner_failure_t solve_failure(
        grasp_evaluation_t const& eval, grasp_alm_config_t const& config) {
        if (!eval.finite()) {
          return planner_failure_t {
            .code = "nonfinite_grasp_evaluation",
            .message = "grasp objective or constraints became non-finite",
            .retryable = true,
          };
        }
        return planner_failure_t {
          .code = "grasp_constraints_infeasible",
          .message = "grasp inequality violation " +
            std::to_string(max_inequality(eval.c_ineq)) +
            " exceeds tolerance " + std::to_string(config.inequality_tol),
          .retryable = true,
        };
      }

      // validate_grasp_problem guarantees at least one ALM round and one
      // trust-region iteration per round.
      void begin_round(
        grasp_lane_t& lane, grasp_generation_config_t const& config) {
        ++lane.alm_rounds;
        lane.cull_margin =
          cull_margin(lane.dual_ineq, lane.eval.obstacle_rows, lane.beta_ineq);
        lane.radius = config.trust_region.radius_init;
        lane.hess.setIdentity();
        lane.iter = 0;
      }

      // Ends the current trust-region run: stop when feasible, otherwise
      // update the multipliers and penalties and begin the next round.
      void end_round(
        grasp_lane_t& lane, grasp_generation_config_t const& config) {
        if (feasible(lane.eval, config.alm)) {
          lane.done = true;
          return;
        }
        lane.dual_ineq =
          (lane.dual_ineq + lane.beta_ineq * lane.eval.c_ineq).cwiseMax(0.0);
        lane.dual_eq += lane.beta_eq * lane.eval.c_eq;
        Scalar const cur_ineq = max_inequality(lane.eval.c_ineq);
        Scalar const cur_eq = max_equality(lane.eval.c_eq);
        if (cur_ineq > lane.prev_ineq / 2.0) {
          lane.beta_ineq *= config.alm.inequality_penalty_increase;
        }
        if (cur_eq > lane.prev_eq / 2.0) {
          lane.beta_eq *= config.alm.equality_penalty_increase;
        }
        lane.prev_ineq = cur_ineq;
        lane.prev_eq = cur_eq;
        if (++lane.alm_iter >= config.alm.max_iters) {
          lane.done = true;
          return;
        }
        begin_round(lane, config);
      }

    }  // namespace

    Scalar initial_cull_margin() {
      return cull_margin(Eigen::VectorXd {}, 0, 1.0);
    }

    grasp_lane_t start_grasp_lane(
      grasp_t const& seed, grasp_evaluation_t eval,
      grasp_generation_config_t const& config) {
      grasp_lane_t lane;
      lane.grasp = seed;
      lane.dual_ineq = Eigen::VectorXd::Zero(eval.c_ineq.size());
      lane.dual_eq = Eigen::VectorXd::Zero(eval.c_eq.size());
      lane.eval = std::move(eval);
      lane.beta_ineq = config.alm.inequality_penalty_init;
      lane.beta_eq = config.alm.equality_penalty_init;
      lane.prev_ineq = std::numeric_limits<Scalar>::infinity();
      lane.prev_eq = std::numeric_limits<Scalar>::infinity();
      begin_round(lane, config);
      return lane;
    }

    grasp_t propose_grasp_step(
      grasp_lane_t& lane, grasp_generation_config_t const& config) {
      ++lane.total_iters;
      lane.current = augmented_value(
        lane.eval, lane.dual_ineq, lane.dual_eq, lane.beta_ineq, lane.beta_eq);
      auto const [step, boundary] = truncated_conjugate_gradient(
        -lane.current.grad, lane.hess, config.trust_region.subproblem_tol,
        lane.radius);
      lane.step = step;
      lane.boundary = boundary;
      return apply_grasp_step(lane.grasp, lane.step);
    }

    void advance_grasp_lane(
      grasp_lane_t& lane, grasp_t const& trial, grasp_evaluation_t trial_eval,
      grasp_generation_config_t const& config) {
      augmented_value_t const& current = lane.current;
      vector7_t const& step = lane.step;
      matrix7_t& hess = lane.hess;
      augmented_value_t const next = augmented_value(
        trial_eval, lane.dual_ineq, lane.dual_eq, lane.beta_ineq, lane.beta_eq);
      Scalar const model = current.objective + current.grad.dot(step) +
        0.5 * step.dot(hess * step);
      Scalar const predicted = current.objective - model;
      Scalar rho = -std::numeric_limits<Scalar>::infinity();
      if (trial_eval.finite() && std::isfinite(predicted) && predicted > 0.0) {
        rho = (current.objective - next.objective) / predicted;
      }

      if (rho > config.trust_region.improvement_tol) {
        matrix7_t transport = matrix7_t::Identity();
        Vector3 const half_rotation = -0.5 * step.segment<3>(3);
        Scalar const angle = half_rotation.norm();
        if (angle > 0.0) {
          transport.block<3, 3>(3, 3) =
            Quaternion {Eigen::AngleAxis<Scalar> {angle, half_rotation / angle}}
              .toRotationMatrix();
        }
        vector7_t const y = transport.transpose() * next.grad - current.grad;
        vector7_t const y_transported = transport * y;
        vector7_t const H_step = transport * hess * step;
        Scalar const y_step = y.dot(step);
        Scalar const step_H_step = step.dot(hess * step);
        if (std::abs(y_step) < 1e-8 || std::abs(step_H_step) < 1e-12) {
          hess.setIdentity();
        } else {
          hess = transport * hess * transport.transpose() +
            y_transported * y_transported.transpose() / y_step -
            H_step * H_step.transpose() / step_H_step;
        }
        lane.grasp = trial;
        lane.eval = std::move(trial_eval);
      }

      if (rho < config.trust_region.gain_ratio_lower) {
        lane.radius *= config.trust_region.radius_reduction;
      } else if (rho > config.trust_region.gain_ratio_upper && lane.boundary) {
        lane.radius = std::min(
          config.trust_region.radius_expansion * lane.radius,
          config.trust_region.radius_max);
      }
      ++lane.iter;
      if (
        step.norm() < config.trust_region.step_tol || !lane.eval.finite() ||
        lane.iter >= config.trust_region.max_iters) {
        end_round(lane, config);
      }
    }

    grasp_result_t finish_grasp_lane(
      grasp_lane_t lane, grasp_generation_config_t const& config) {
      bool const solved = feasible(lane.eval, config.alm);
      planner_failure_t const failure =
        solved ? planner_failure_t {} : solve_failure(lane.eval, config.alm);
      grasp_candidate_t candidate {
        .grasp = lane.grasp,
        .score = lane.eval.score,
        .contacts = std::move(lane.eval.contacts),
        .solver =
          planner_solver_stats_t {
            .iters = lane.total_iters,
            .converged = solved,
            .objective = lane.eval.objective,
            .grad_norm = lane.eval.grad.norm(),
          },
        .failure = failure,
      };
      return grasp_result_t {
        .status = solved ? solve_status_e::success : solve_status_e::infeasible,
        .candidates = {std::move(candidate)},
        .selected_index = solved ? std::optional<std::size_t> {0} : std::nullopt,
        .failure = failure,
      };
    }

  }  // namespace grasp_detail

  grasp_result_t solve_grasp_pose(
    grasp_problem_t const& problem, grasp_generation_config_t const& config,
    grasp_refinement_profile_t* profile) {
    if (profile != nullptr) {
      *profile = {};
    }
    grasp_detail::ProfileTimer const timer {grasp_detail::profile_field(
      profile, &grasp_refinement_profile_t::solve_seconds)};
    if (
      auto const failure =
        grasp_detail::validate_grasp_problem(problem, config)) {
      return grasp_result_t {
        .status = solve_status_e::invalid_problem,
        .candidates = {},
        .selected_index = std::nullopt,
        .failure = *failure,
      };
    }

    grasp_detail::grasp_layout_t const layout =
      grasp_detail::make_grasp_layout(problem);
    grasp_detail::grasp_lane_t lane = grasp_detail::start_grasp_lane(
      problem.seed,
      grasp_detail::evaluate_grasp(
        problem, config, problem.seed, layout,
        grasp_detail::initial_cull_margin(), profile),
      config);
    while (!lane.done) {
      grasp_t const trial = grasp_detail::propose_grasp_step(lane, config);
      grasp_detail::advance_grasp_lane(
        lane, trial,
        grasp_detail::evaluate_grasp(
          problem, config, trial, layout, lane.cull_margin, profile),
        config);
    }
    if (profile != nullptr) {
      profile->alm_iters = lane.alm_rounds;
      profile->tr_iters = lane.total_iters;
    }
    return grasp_detail::finish_grasp_lane(std::move(lane), config);
  }

}  // namespace stacking_core
