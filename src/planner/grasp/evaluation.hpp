#pragma once

#include "../profile_timer.hpp"

#include <stacking_core/geometry/bounding_volume.hpp>
#include <stacking_core/planner/grasp.hpp>
#include <stacking_core/planner/grasp/simulation.hpp>

#include <Eigen/Core>

#include <optional>
#include <string>
#include <vector>

namespace stacking_core::grasp_detail {

  using vector7_t = Eigen::Matrix<Scalar, 7, 1>;
  using matrix67_t = Eigen::Matrix<Scalar, 6, 7>;
  using matrix7_t = Eigen::Matrix<Scalar, 7, 7>;
  using matrix3x7_t = Eigen::Matrix<Scalar, 3, 7>;
  using matrix_x7_t = Eigen::Matrix<Scalar, Eigen::Dynamic, 7>;

  using detail::ProfileTimer;

  [[nodiscard]] inline double* profile_field(
    grasp_refinement_profile_t* profile,
    double grasp_refinement_profile_t::* field) {
    return profile == nullptr ? nullptr : &(profile->*field);
  }

  struct grasp_evaluation_t {
    Scalar objective = 0.0;
    Scalar score = 0.0;
    vector7_t grad = vector7_t::Zero();
    Eigen::VectorXd c_ineq;
    Eigen::VectorXd c_eq;
    matrix_x7_t jac_ineq;
    matrix_x7_t jac_eq;
    std::vector<grasp_contact_t> contacts;
    // Leading c_ineq rows that hold hand/obstacle clearance; only these may
    // be culled.
    Eigen::Index obstacle_rows = 0;

    [[nodiscard]] bool finite() const noexcept;
  };

  struct joint_evaluation_t {
    Scalar objective = 0.0;
    Scalar score = 0.0;
    Eigen::VectorXd grad;
    Eigen::VectorXd c_ineq;
    Eigen::VectorXd c_eq;
    Eigen::MatrixXd jac_ineq;
    Eigen::MatrixXd jac_eq;
    grasp_t grasp;
    std::vector<grasp_contact_t> contacts;

    [[nodiscard]] bool finite() const noexcept;
  };

  struct grasp_dynamics_config_t {
    Scalar target_margin = 0.0;
    Scalar obstacle_margin = 0.0;
    Scalar plane_margin = 0.0;
  };

  struct grasp_dynamics_contact_t {
    diffable_contact_feature_t feature;
    matrix3x7_t d_point_first = matrix3x7_t::Zero();
    vector7_t d_gap = vector7_t::Zero();
    bool target_contact = false;
    std::optional<grasp_contact_side_e> side;
  };

  // A collision body of the gripper at a grasp. jac maps the grasp variables
  // [translation, rotation in the grasp frame, opening] to the body twist
  // [translation velocity in the frame, angular velocity in the body frame].
  struct hand_body_t {
    BodyInstance body;
    matrix67_t jac = matrix67_t::Zero();
    bool moves_with_opening = false;
  };

  // The closed hand at grasp.opening, or the open hand at opening_upper with
  // a zero opening column when include_opening is false.
  [[nodiscard]] std::vector<hand_body_t> instantiate_hand(
    gripper_model_t const& gripper, grasp_t const& grasp, bool include_opening);

  [[nodiscard]] std::optional<planner_failure_t> validate_grasp_problem(
    grasp_problem_t const& problem, grasp_generation_config_t const& config);

  // Obstacles of every phase and their frame-space geometry bounds, shared by
  // all evaluations of one problem. It refers to the problem's scenes.
  struct grasp_layout_t {
    struct phase_t {
      std::vector<BodyInstance const*> obstacles;
      std::vector<std::vector<BoundingVolume>> obstacle_bounds;
    };
    std::vector<phase_t> phases;
  };

  [[nodiscard]] grasp_layout_t make_grasp_layout(grasp_problem_t const& problem);

  // One inequality row: its value and gradient in the grasp variables.
  struct grasp_row_t {
    Scalar value = 0.0;
    vector7_t jac = vector7_t::Zero();
  };

  // One hand geometry of the closed hand at the unshifted grasp, against
  // every supported target geometry in order.
  struct grasp_target_pairs_t {
    std::size_t body = 0;
    GeometryId geometry;
    std::vector<diffable_contact_feature_t> features;
  };

  // The narrow-phase part of one evaluation: obstacle clearance rows in
  // their fixed order, and the target features from which assembly picks
  // each hand geometry's contact.
  struct grasp_features_t {
    std::vector<grasp_row_t> obstacle_rows;
    std::vector<hand_body_t> target_hand;
    std::vector<grasp_target_pairs_t> target;
  };

  // An obstacle clearance row whose bounds prove gap > margin + cull_margin
  // is culled: it stores -cull_margin and a zero Jacobian row instead of a
  // narrow-phase result. With cull_margin = 2 max(obstacle duals) / beta +
  // 1e-9, a culled row is inactive and keeps a zero dual under the true and
  // the stored value alike, so the augmented Lagrangian, its gradient and the
  // multiplier update are unchanged. An infinite margin evaluates every row.
  [[nodiscard]] grasp_evaluation_t evaluate_grasp(
    grasp_problem_t const& problem, grasp_generation_config_t const& config,
    grasp_t const& grasp, grasp_layout_t const& layout, Scalar cull_margin,
    grasp_refinement_profile_t* profile = nullptr);

  // evaluate_grasp() is assemble_grasp_evaluation(collect_grasp_features()).
  [[nodiscard]] grasp_features_t collect_grasp_features(
    grasp_problem_t const& problem, grasp_generation_config_t const& config,
    grasp_t const& grasp, grasp_layout_t const& layout, Scalar cull_margin,
    grasp_refinement_profile_t* profile = nullptr);

  [[nodiscard]] grasp_evaluation_t assemble_grasp_evaluation(
    grasp_problem_t const& problem, grasp_generation_config_t const& config,
    grasp_t const& grasp, grasp_features_t features,
    grasp_refinement_profile_t* profile = nullptr);

  // Evaluates every row of a one-off problem.
  [[nodiscard]] grasp_evaluation_t evaluate_grasp(
    grasp_problem_t const& problem, grasp_generation_config_t const& config,
    grasp_t const& grasp);

  [[nodiscard]] grasp_t apply_grasp_step(
    grasp_t const& grasp, Eigen::Ref<vector7_t const> step);

  [[nodiscard]] joint_evaluation_t evaluate_joint(
    joint_grasp_problem_t const& problem,
    grasp_generation_config_t const& config, Eigen::VectorXd const& variables);

  // solve_joint_grasp's problem check, its starting variables (phase-0
  // joints, opening, then the joints of later phases), and its result from
  // final variables and their evaluation.
  [[nodiscard]] std::optional<planner_failure_t> validate_joint_problem(
    joint_grasp_problem_t const& problem, grasp_generation_config_t const& config);

  // simulate_grasp's check of its problem and configuration: the
  // invalid_problem result, or nullopt.
  [[nodiscard]] std::optional<grasp_simulation_result_t> invalid_grasp_simulation(
    grasp_simulation_problem_t const& problem, grasp_simulation_config_t const& config);

  // simulate_grasp's result from another solver's pre-step grasps and the
  // velocity entering its last step: the last step is replayed in FP64 and
  // the result decided as simulate_grasp decides it.
  [[nodiscard]] grasp_simulation_result_t finish_grasp_simulation(
    grasp_simulation_problem_t const& problem, grasp_simulation_config_t const& config,
    std::vector<grasp_t> trajectory, vector7_t velocity);

  [[nodiscard]] Eigen::VectorXd initial_joint_variables(
    joint_grasp_problem_t const& problem);

  [[nodiscard]] joint_grasp_result_t finish_joint_grasp(
    joint_grasp_problem_t const& problem, grasp_generation_config_t const& config,
    Eigen::VectorXd const& variables, joint_evaluation_t eval, int total_iters);

  [[nodiscard]] Matrix6X body_pose_jacobian(
    KinematicSnapshot const& snapshot, LinkId link,
    pose_t const& link_from_body);

  // Shared collision/Jacobian boundary for grasp optimization and the
  // quasi-dynamic validator. The first phase is the fixed validation scene.
  [[nodiscard]] std::vector<grasp_dynamics_contact_t>
  evaluate_grasp_dynamics_contacts(
    grasp_problem_t const& problem, grasp_t const& grasp,
    grasp_dynamics_config_t const& config);

}  // namespace stacking_core::grasp_detail
