#pragma once

#include "evaluation.hpp"

namespace stacking_core::grasp_detail {

  struct augmented_value_t {
    Scalar objective = 0.0;
    vector7_t grad = vector7_t::Zero();
  };

  // One seed's pose solve as a resumable state: an ALM loop around a
  // trust-region BFGS that needs one evaluation per trust-region iteration.
  // A driver evaluates the seed, then repeats propose_grasp_step(), an
  // evaluation of the returned grasp with cull_margin, and
  // advance_grasp_lane() until done.
  struct grasp_lane_t {
    grasp_t grasp;
    grasp_evaluation_t eval;
    Eigen::VectorXd dual_ineq;
    Eigen::VectorXd dual_eq;
    Scalar beta_ineq = 0.0;
    Scalar beta_eq = 0.0;
    Scalar prev_ineq = 0.0;
    Scalar prev_eq = 0.0;
    int alm_iter = 0;
    int alm_rounds = 0;
    int iter = 0;
    int total_iters = 0;
    // The current trust-region run.
    Scalar radius = 0.0;
    matrix7_t hess = matrix7_t::Identity();
    // Margin with which trial grasps of this ALM round are evaluated.
    Scalar cull_margin = 0.0;
    // The pending trial.
    augmented_value_t current;
    vector7_t step = vector7_t::Zero();
    bool boundary = false;
    bool done = false;
  };

  // The culling margin of the seed evaluation, before any multiplier exists.
  [[nodiscard]] Scalar initial_cull_margin();

  [[nodiscard]] grasp_lane_t start_grasp_lane(
    grasp_t const& seed, grasp_evaluation_t eval,
    grasp_generation_config_t const& config);

  // Requires !lane.done.
  [[nodiscard]] grasp_t propose_grasp_step(
    grasp_lane_t& lane, grasp_generation_config_t const& config);

  void advance_grasp_lane(
    grasp_lane_t& lane, grasp_t const& trial, grasp_evaluation_t trial_eval,
    grasp_generation_config_t const& config);

  [[nodiscard]] grasp_result_t finish_grasp_lane(
    grasp_lane_t lane, grasp_generation_config_t const& config);

}  // namespace stacking_core::grasp_detail
