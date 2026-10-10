#pragma once
#include "../../cuda/math.cuh"
#include "robot.hpp"

namespace stacking_core::cuda_detail {
using robot_jacobian_t = mat_t<6, robot_max_dof>;

// Link poses and the frame-space axis of each link's joint, as
// forward_kinematics.
__device__ inline void robot_poses(robot_chain_t const& chain, float const* q,
                                   cuda_pose_t* poses, vec_t* axes) {
  for (int i = 0; i < chain.link_count; ++i) {
    robot_link_t const& link = chain.links[i];
    if (link.parent < 0) {
      poses[i] = link.parent_from_child;
      continue;
    }
    vec_t const axis = vec(link.axis[0], link.axis[1], link.axis[2]);
    float const position = link.dof < 0 ? 0.f : link.offset + link.multiplier * q[link.dof];
    cuda_pose_t motion;
    if (link.type == chain_joint_e::revolute) {
      float const s = sinf(0.5f * position);
      motion.value[3] = s * axis(0);
      motion.value[4] = s * axis(1);
      motion.value[5] = s * axis(2);
      motion.value[6] = cosf(0.5f * position);
    } else if (link.type == chain_joint_e::prismatic) {
      motion.value[0] = position * axis(0);
      motion.value[1] = position * axis(1);
      motion.value[2] = position * axis(2);
    }
    poses[i] = compose(poses[link.parent], compose(link.parent_from_child, motion));
    axes[i] = rotation(poses[link.parent]) * (rotation(link.parent_from_child) * axis);
  }
}

// The geometric Jacobian of a link: rows [frame translation velocity; frame
// angular velocity], one column per degree of freedom. Summing each ancestor
// joint's twist equals the parent-to-child recursion of forward_kinematics.
__device__ inline robot_jacobian_t robot_link_jacobian(robot_chain_t const& chain,
                                                       cuda_pose_t const* poses,
                                                       vec_t const* axes, int link) {
  robot_jacobian_t out;
  vec_t const target = position(poses[link]);
  for (int i = link; chain.links[i].parent >= 0; i = chain.links[i].parent) {
    robot_link_t const& joint = chain.links[i];
    if (joint.dof < 0)
      continue;
    vec_t const axis = axes[i] * joint.multiplier;
    if (joint.type == chain_joint_e::revolute) {
      vec_t const linear = cross(axis, target - position(poses[i]));
      for (int r = 0; r < 3; ++r) {
        out(r, joint.dof) += linear(r);
        out(3 + r, joint.dof) += axis(r);
      }
    } else if (joint.type == chain_joint_e::prismatic) {
      for (int r = 0; r < 3; ++r)
        out(r, joint.dof) += axis(r);
    }
  }
  return out;
}

// body_pose_jacobian: the pose Jacobian of a body fixed to a link, rows
// [frame translation velocity; body angular velocity].
__device__ inline robot_jacobian_t robot_body_jacobian(robot_jacobian_t const& link_jacobian,
                                                       cuda_pose_t const& frame_from_link,
                                                       cuda_pose_t const& link_from_body) {
  matrix_t const R_link = rotation(frame_from_link);
  vec_t const offset = R_link * position(link_from_body);
  matrix_t const R_body_t = trans(R_link * rotation(link_from_body));
  robot_jacobian_t out;
  for (int c = 0; c < robot_max_dof; ++c) {
    vec_t const angular =
        vec(link_jacobian(3, c), link_jacobian(4, c), link_jacobian(5, c));
    vec_t const lever = cross(offset, angular);
    vec_t const body_angular = R_body_t * angular;
    for (int r = 0; r < 3; ++r) {
      out(r, c) = link_jacobian(r, c) - lever(r);
      out(3 + r, c) = body_angular(r);
    }
  }
  return out;
}
} // namespace stacking_core::cuda_detail
