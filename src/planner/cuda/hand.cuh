#pragma once
#include "../../cuda/math.cuh"
#include "hand.hpp"

namespace stacking_core::cuda_detail {
struct grasp_hand_body_t {
  cuda_pose_t frame_from_body;
  // Rows [frame translation velocity; body angular velocity], columns
  // [grasp translation, grasp rotation, opening], as hand_body_t::jac.
  mat_t<6, 7> jac;
  bool moves_with_opening = false;
};

// The FP32 counterpart of grasp_detail::instantiate_hand for one grasp.
__device__ inline void hand_kinematics(grasp_hand_t const& hand,
                                       cuda_pose_t frame_from_grasp, float opening,
                                       bool include_opening, grasp_hand_body_t* bodies) {
  cuda_pose_t poses[grasp_hand_max_links];
  // d(position)/d(opening) in the frame and d(angle)/d(opening) in the frame.
  vec_t linear[grasp_hand_max_links], angular[grasp_hand_max_links];
  for (int i = 0; i < hand.link_count; ++i) {
    grasp_hand_link_t const& link = hand.links[i];
    if (link.parent < 0) {
      poses[i] = compose(frame_from_grasp, hand.grasp_from_root);
      linear[i] = vec(0, 0, 0);
      angular[i] = vec(0, 0, 0);
      continue;
    }
    float const q = link.position + link.rate * opening;
    vec_t const axis = vec(link.axis[0], link.axis[1], link.axis[2]);
    cuda_pose_t motion;
    if (link.type == chain_joint_e::revolute) {
      float const s = sinf(0.5f * q);
      motion.value[3] = s * axis(0);
      motion.value[4] = s * axis(1);
      motion.value[5] = s * axis(2);
      motion.value[6] = cosf(0.5f * q);
    } else if (link.type == chain_joint_e::prismatic) {
      motion.value[0] = q * axis(0);
      motion.value[1] = q * axis(1);
      motion.value[2] = q * axis(2);
    }
    int const parent = link.parent;
    poses[i] = compose(poses[parent], compose(link.parent_from_child, motion));
    vec_t const lever = position(poses[i]) - position(poses[parent]);
    angular[i] = angular[parent];
    linear[i] = linear[parent] + cross(angular[parent], lever);
    if (link.type != chain_joint_e::fixed) {
      vec_t const axis_in_frame =
          rotation(poses[parent]) * (rotation(link.parent_from_child) * axis);
      if (link.type == chain_joint_e::revolute)
        angular[i] = angular[i] + axis_in_frame * link.rate;
      else
        linear[i] = linear[i] + axis_in_frame * link.rate;
    }
  }

  matrix_t const R_grasp = rotation(frame_from_grasp);
  for (int b = 0; b < hand.body_count; ++b) {
    int const index = hand.body_links[b];
    grasp_hand_body_t& out = bodies[b];
    out.frame_from_body = poses[index];
    matrix_t const R_body = rotation(poses[index]);
    vec_t const grasp_position =
        trans(R_grasp) * (position(poses[index]) - position(frame_from_grasp));
    matrix_t const lever = -(R_grasp * skew(grasp_position));
    matrix_t const angular_map = trans(R_body) * R_grasp;
    vec_t const opening_angular = trans(R_body) * angular[index];
    out.jac = mat_t<6, 7>{};
    for (int r = 0; r < 3; ++r) {
      out.jac(r, r) = 1.f;
      for (int c = 0; c < 3; ++c) {
        out.jac(r, 3 + c) = lever(r, c);
        out.jac(3 + r, 3 + c) = angular_map(r, c);
      }
      out.jac(r, 6) = linear[index](r);
      out.jac(3 + r, 6) = opening_angular(r);
    }
    float largest = 0.f;
    for (int r = 0; r < 6; ++r)
      largest = fmaxf(largest, fabsf(out.jac(r, 6)));
    out.moves_with_opening = largest > 1e-12f;
    if (!include_opening)
      for (int r = 0; r < 6; ++r)
        out.jac(r, 6) = 0.f;
  }
}
} // namespace stacking_core::cuda_detail
