#include "robot.hpp"
#include "../../cuda/packing.hpp"

#include <stacking_core/kinematics.hpp>

#include <stdexcept>

namespace stacking_core::cuda_detail {
robot_chain_t pack_robot_chain(KinematicState const& state,
                               std::vector<std::uint64_t>& link_ids) {
  KinematicModel const& model = state.model();
  if (model.linkCount() > robot_max_links || model.degreeOfFreedomCount() > robot_max_dof) {
    throw std::invalid_argument("CUDA robot chain has too many links or degrees of freedom");
  }
  Eigen::VectorXd const zero = Eigen::VectorXd::Zero(model.degreeOfFreedomCount());
  robot_chain_t chain;
  chain.dof = static_cast<int>(model.degreeOfFreedomCount());
  // Breadth-first from every root keeps parents before children.
  link_ids.clear();
  for (LinkId root : model.roots()) {
    link_ids.push_back(root.value());
  }
  for (std::size_t i = 0; i < link_ids.size(); ++i) {
    LinkId const link {link_ids[i]};
    robot_link_t& packed = chain.links[i];
    if (kinematic_joint_t const* joint = model.parentJoint(link)) {
      for (std::size_t p = 0; p < i; ++p) {
        if (link_ids[p] == joint->parent.value()) {
          packed.parent = static_cast<int>(p);
        }
      }
      packed.type = joint->type == joint_type_e::revolute    ? chain_joint_e::revolute
                    : joint->type == joint_type_e::prismatic ? chain_joint_e::prismatic
                                                             : chain_joint_e::fixed;
      packed.parent_from_child = pack_pose(joint->parent_from_child_zero);
      for (int k = 0; k < 3; ++k) {
        packed.axis[k] = pack_scalar(joint->axis[k]);
      }
      if (std::optional<std::size_t> const dof = model.degreeOfFreedomIndex(joint->id)) {
        Eigen::VectorXd unit = zero;
        unit(static_cast<Eigen::Index>(*dof)) = 1.0;
        Scalar const offset = model.jointPosition(joint->id, zero);
        packed.dof = static_cast<int>(*dof);
        packed.offset = pack_scalar(offset);
        packed.multiplier = pack_scalar(model.jointPosition(joint->id, unit) - offset);
      }
    } else {
      packed.parent_from_child = pack_pose(state.frameFromRoot(link));
    }
    for (JointId child : model.childJoints(link)) {
      link_ids.push_back(model.joint(child).child.value());
    }
  }
  chain.link_count = static_cast<int>(link_ids.size());
  return chain;
}

} // namespace stacking_core::cuda_detail
