#include "assembly.hpp"
#include "../../cuda/packing.hpp"
#include "../grasp/force.hpp"

#include <stacking_core/collision.hpp>
#include <stacking_core/geometry/plane.hpp>
#include <stacking_core/planner/grasp.hpp>

#include <stdexcept>

namespace stacking_core::cuda_detail {
grasp_assembly_t pack_grasp_assembly(grasp_problem_t const& problem,
                                     grasp_generation_config_t const& config) {
  grasp_assembly_t out;
  phase_scene_t const& ref = problem.phases.front();
  BodyInstance const& target = ref.scene.body(ref.target);
  for (int k = 0; k < 3; ++k)
    out.target_position[k] = pack_scalar(target.frameFromBody().position[k]);

  // The slots and pairs of collect_target_pairs, in its order.
  for (std::size_t b = 0; b < problem.gripper.collision_bodies.size(); ++b) {
    grasp_link_body_t const& binding = problem.gripper.collision_bodies[b];
    for (std::size_t g = 0; g < binding.body_model->geometryCount(); ++g) {
      Geometry const& geometry = binding.body_model->geometry(g);
      grasp_target_slot_t slot;
      slot.body = static_cast<int>(b);
      slot.pair_offset = out.pair_count;
      for (std::size_t t = 0; t < target.model().geometryCount(); ++t) {
        Geometry const& other = target.model().geometry(t);
        if (!supports_collision_pair(geometry.type(), other.type()))
          continue;
        if (out.pair_count == grasp_max_target_pairs)
          throw std::invalid_argument("CUDA grasp assembly has too many target pairs");
        Vector3 const center = target.frameFromGeometry(other.id()).position;
        for (int k = 0; k < 3; ++k)
          out.pair_center[out.pair_count][k] = pack_scalar(center[k]);
        ++out.pair_count;
        ++slot.pair_count;
      }
      if (slot.pair_count == 0)
        continue;
      for (grasp_contact_geometry_t const& role : problem.gripper.contact_geometries) {
        if (role.entity != binding.entity || role.geometry != geometry.id())
          continue;
        slot.role = role.type == grasp_contact_type_e::pad ? grasp_role_e::pad
                                                            : grasp_role_e::tooth;
        slot.left = role.side == grasp_contact_side_e::left;
        slot.order = role.order;
        slot.enforce = role.enforce_contact;
        slot.force = role.contributes_force;
        break;
      }
      if (out.slot_count == grasp_max_target_slots)
        throw std::invalid_argument("CUDA grasp assembly has too many target slots");
      out.slots[out.slot_count++] = slot;
    }
  }

  for (phase_scene_t const& phase : problem.phases) {
    pose_t const phase_from_ref =
        compose(phase.scene.body(phase.target).frameFromBody(),
                inverse(target.frameFromBody()));
    for (EntityId id : phase.scene.entityIds()) {
      BodyInstance const& body = phase.scene.body(id);
      for (std::size_t g = 0; g < body.model().geometryCount(); ++g) {
        Geometry const& geometry = body.model().geometry(g);
        if (geometry.type() != geometry_type_e::plane)
          continue;
        if (out.plane_count == grasp_max_planes)
          throw std::invalid_argument("CUDA grasp assembly has too many planes");
        Vector3 const normal = phase_from_ref.orientation.conjugate() *
            static_cast<PlaneGeometry const&>(geometry).normal(body.frameFromBody());
        for (int k = 0; k < 3; ++k)
          out.plane_normal[out.plane_count][k] = pack_scalar(normal[k]);
        ++out.plane_count;
      }
    }
  }

  grasp_cost_weights_t const& cost = config.cost;
  out.cost = {pack_scalar(cost.antipodal_normal), pack_scalar(cost.antipodal_position),
              pack_scalar(cost.align),            pack_scalar(cost.enclosure),
              pack_scalar(cost.radial_distance),  pack_scalar(cost.center_distance),
              pack_scalar(cost.contact),          pack_scalar(cost.teeth_fit),
              pack_scalar(cost.teeth_align),      pack_scalar(cost.flatness)};
  grasp_score_weights_t const& score = config.score;
  out.score = {pack_scalar(score.center_distance), pack_scalar(score.align),
               pack_scalar(score.enclosure),       pack_scalar(score.radial_distance),
               pack_scalar(score.teeth_gap),       pack_scalar(score.teeth_fit),
               pack_scalar(score.teeth_align)};
  out.separate_margin = pack_scalar(config.separate_margin);
  out.contact_margin = pack_scalar(config.contact_margin);
  out.opening_lower = pack_scalar(problem.gripper.opening_lower);
  out.opening_upper = pack_scalar(problem.gripper.opening_upper);

  grasp_force_config_t const& force = config.force;
  out.force_enabled = force.enabled;
  if (force.enabled && force.solver != grasp_force_solver_e::cone_admm)
    throw std::invalid_argument("CUDA grasp assembly supports only the cone_admm force");
  for (int c = 0; c < 6; ++c)
    out.force_weight[c] = pack_scalar(force.weight.wrench * (c < 3 ? 1.0 : force.weight.moment));
  std::array<Vector6, 5> const wrenches = grasp_detail::disturbance_wrenches(force.wrench_scale);
  for (int w = 0; w < 5; ++w)
    for (int c = 0; c < 6; ++c)
      out.wrench[w][c] = pack_scalar(wrenches[w][c]);
  out.rho = pack_scalar(force.rho);
  out.complementarity = pack_scalar(force.weight.complementarity);
  return out;
}

} // namespace stacking_core::cuda_detail
