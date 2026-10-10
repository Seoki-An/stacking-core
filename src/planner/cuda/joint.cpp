#include "joint.hpp"
#include "../../cuda/packing.hpp"

#include <stacking_core/planner/grasp.hpp>

#include <algorithm>
#include <stdexcept>

namespace stacking_core::cuda_detail {
joint_problem_t pack_joint_problem(joint_grasp_problem_t const& problem) {
  if (problem.initial_states.size() > static_cast<std::size_t>(joint_max_phases)) {
    throw std::invalid_argument("CUDA joint grasps have at most two phases");
  }
  KinematicState const& state = problem.initial_states.front();
  KinematicModel const& model = state.model();
  joint_problem_t out;
  std::vector<std::uint64_t> link_ids;
  out.chain = pack_robot_chain(state, link_ids);
  out.grasp_link = static_cast<int>(
    std::find(link_ids.begin(), link_ids.end(), problem.grasp_link.value()) - link_ids.begin());
  out.phases = static_cast<int>(problem.initial_states.size());
  out.link_from_grasp = pack_pose(problem.link_from_grasp);
  // The rows of evaluate_joint's joint_limits, in model joint order.
  Eigen::VectorXd const zero = Eigen::VectorXd::Zero(model.degreeOfFreedomCount());
  for (std::size_t i = 0; i < model.jointCount(); ++i) {
    kinematic_joint_t const& joint = model.joint(i);
    std::optional<std::size_t> const dof = model.degreeOfFreedomIndex(joint.id);
    if (!joint.limit.has_value() || !dof.has_value()) {
      continue;
    }
    if (out.limit_count >= robot_max_dof) {
      throw std::invalid_argument("CUDA joint grasps have too many limited joints");
    }
    Eigen::VectorXd unit = zero;
    unit(static_cast<Eigen::Index>(*dof)) = 1.0;
    Scalar const offset = model.jointPosition(joint.id, zero);
    out.limits[out.limit_count++] = joint_limit_t{
        .index = static_cast<int>(*dof),
        .coefficient = pack_scalar(model.jointPosition(joint.id, unit) - offset),
        .offset = pack_scalar(offset),
        .lower = pack_scalar(joint.limit->lower),
        .upper = pack_scalar(joint.limit->upper),
    };
  }
  if (out.phases > 1) {
    phase_scene_t const& ref = problem.grasp.phases.front();
    phase_scene_t const& second = problem.grasp.phases[1];
    out.ref_from_phase = pack_pose(compose(ref.scene.body(ref.target).frameFromBody(),
                                           inverse(second.scene.body(second.target).frameFromBody())));
  }
  return out;
}

joint_solve_params_t pack_joint_solve_params(grasp_generation_config_t const& config) {
  grasp_trust_region_config_t const& tr = config.trust_region;
  grasp_alm_config_t const& alm = config.alm;
  joint_solve_params_t out;
  out.subproblem_tol = pack_scalar(tr.subproblem_tol);
  out.radius_init = pack_scalar(tr.radius_init);
  out.radius_max = pack_scalar(tr.radius_max);
  out.radius_reduction = pack_scalar(tr.radius_reduction);
  out.radius_expansion = pack_scalar(tr.radius_expansion);
  out.gain_ratio_lower = pack_scalar(tr.gain_ratio_lower);
  out.gain_ratio_upper = pack_scalar(tr.gain_ratio_upper);
  out.improvement_tol = pack_scalar(tr.improvement_tol);
  out.step_tol = pack_scalar(tr.step_tol);
  out.tr_max_iters = tr.max_iters;
  out.inequality_tol = pack_scalar(alm.inequality_tol);
  out.equality_tol = pack_scalar(alm.equality_tol);
  out.inequality_penalty_init = pack_scalar(alm.inequality_penalty_init);
  out.inequality_penalty_increase = pack_scalar(alm.inequality_penalty_increase);
  out.equality_penalty_init = pack_scalar(alm.equality_penalty_init);
  out.equality_penalty_increase = pack_scalar(alm.equality_penalty_increase);
  out.alm_max_iters = alm.max_iters;
  return out;
}

} // namespace stacking_core::cuda_detail
