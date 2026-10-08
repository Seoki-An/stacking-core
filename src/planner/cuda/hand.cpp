#include "hand.hpp"
#include "../../cuda/packing.hpp"

#include <stacking_core/planner/grasp.hpp>

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace stacking_core::cuda_detail {
grasp_hand_t pack_grasp_hand(gripper_model_t const& gripper) {
  KinematicModel const& model = gripper.state.model();
  if (model.parentJoint(gripper.root_link) != nullptr) {
    throw std::invalid_argument("CUDA grasp hand root link must be a kinematic root");
  }
  if (gripper.collision_bodies.size() > grasp_hand_max_bodies) {
    throw std::invalid_argument("CUDA grasp hand has too many collision bodies");
  }

  // Joint positions at the opening offset and their change per unit opening.
  Eigen::VectorXd const zero = Eigen::VectorXd::Zero(gripper.opening_offset.size());
  grasp_hand_t hand;
  hand.grasp_from_root = pack_pose(gripper.grasp_from_root);
  hand.opening_upper = pack_scalar(gripper.opening_upper);
  std::vector<LinkId> order {gripper.root_link};
  for (std::size_t i = 0; i < order.size(); ++i) {
    LinkId const link = order[i];
    grasp_hand_link_t& packed = hand.links[i];
    if (kinematic_joint_t const* joint = model.parentJoint(link)) {
      for (std::size_t p = 0; p < i; ++p) {
        if (order[p] == joint->parent) {
          packed.parent = static_cast<int>(p);
        }
      }
      packed.type = joint->type == joint_type_e::revolute
          ? grasp_joint_e::revolute
          : joint->type == joint_type_e::prismatic ? grasp_joint_e::prismatic
                                                   : grasp_joint_e::fixed;
      packed.parent_from_child = pack_pose(joint->parent_from_child_zero);
      for (int k = 0; k < 3; ++k) {
        packed.axis[k] = pack_scalar(joint->axis[k]);
      }
      Scalar const start = model.jointPosition(joint->id, gripper.opening_offset);
      packed.position = pack_scalar(start);
      packed.rate = pack_scalar(model.jointPosition(joint->id, gripper.opening_direction) -
                                model.jointPosition(joint->id, zero));
    }
    for (JointId child : model.childJoints(link)) {
      order.push_back(model.joint(child).child);
    }
    if (order.size() > grasp_hand_max_links) {
      throw std::invalid_argument("CUDA grasp hand has too many links");
    }
  }
  hand.link_count = static_cast<int>(order.size());
  hand.body_count = static_cast<int>(gripper.collision_bodies.size());
  for (std::size_t b = 0; b < gripper.collision_bodies.size(); ++b) {
    auto const found = std::find(order.begin(), order.end(), gripper.collision_bodies[b].link);
    if (found == order.end()) {
      throw std::invalid_argument("CUDA grasp hand bodies must hang from the root link");
    }
    hand.body_links[b] = static_cast<int>(found - order.begin());
  }
  return hand;
}

} // namespace stacking_core::cuda_detail
