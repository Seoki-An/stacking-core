#include "motion_path.hpp"
#include "../../cuda/packing.hpp"
#include "../motion_detail.hpp"

#include <stacking_core/collision.hpp>
#include <stacking_core/geometry/plane.hpp>
#include <stacking_core/planner/motion.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace stacking_core::cuda_detail {
motion_problem_tables_t pack_motion_problem(SceneView const& scene,
                                            motion_robot_t const& robot,
                                            std::optional<attachment_t> const& attachment,
                                            motion_planning_config_t const& config) {
  motion_problem_tables_t out;
  motion_layout_t& layout = out.layout;
  std::vector<std::uint64_t> link_ids;
  layout.chain = pack_robot_chain(robot.initial_state, link_ids);
  auto link_index = [&](LinkId link) {
    auto const found = std::find(link_ids.begin(), link_ids.end(), link.value());
    if (found == link_ids.end()) {
      throw std::invalid_argument("CUDA motion link is not in the robot chain");
    }
    return static_cast<int>(found - link_ids.begin());
  };
  layout.tool_link = link_index(robot.tool_link);
  layout.link_from_tool = pack_pose(robot.link_from_tool);
  layout.grasped = attachment.has_value();
  motion_detail::joint_bounds_t const bounds =
      motion_detail::make_joint_bounds(robot.initial_state.model());
  // Limits round inward, so that a path clamped in FP32 is within them in FP64.
  for (int d = 0; d < layout.chain.dof; ++d) {
    float lower = static_cast<float>(bounds.lower(d));
    float upper = static_cast<float>(bounds.upper(d));
    if (lower < bounds.lower(d)) {
      lower = std::nextafter(lower, std::numeric_limits<float>::infinity());
    }
    if (upper > bounds.upper(d)) {
      upper = std::nextafter(upper, -std::numeric_limits<float>::infinity());
    }
    layout.lower[d] = lower;
    layout.upper[d] = upper;
    layout.full_revolution[d] = bounds.full_revolution[static_cast<std::size_t>(d)];
  }
  layout.weights = {pack_scalar(config.smooth_weight),
                    pack_scalar(config.boundary_weight),
                    pack_scalar(config.collision_weight),
                    pack_scalar(config.joint_limit_weight),
                    pack_scalar(config.smooth_boundary_alpha),
                    pack_scalar(config.swing_smoothness_scale),
                    pack_scalar(config.collision_margin),
                    pack_scalar(config.joint_limit_margin),
                    pack_scalar(config.grasped_boundary_pos_scale),
                    pack_scalar(config.grasped_boundary_rot_scale),
                    pack_scalar(config.collision_penetration_clamp)};

  // Moving bodies: the robot's collision bodies, then the carried target.
  struct moving_t {
    EntityId entity;
    BodyModel const* model;
  };
  std::vector<moving_t> moving;
  std::vector<EntityId> ids(scene.entityIds().begin(), scene.entityIds().end());
  for (motion_link_body_t const& binding : robot.collision_bodies) {
    layout.moving[moving.size()] = {link_index(binding.link), cuda_pose_t{}};
    out.moving_view.push_back(static_cast<int>(ids.size()));
    ids.push_back(binding.entity);
    moving.push_back({binding.entity, binding.body_model.get()});
    if (moving.size() == motion_max_moving) {
      throw std::invalid_argument("CUDA motion robot has too many collision bodies");
    }
  }
  if (attachment.has_value()) {
    layout.moving[moving.size()] = {link_index(attachment->link),
                                    pack_pose(attachment->link_from_body)};
    out.moving_view.push_back(static_cast<int>(
        std::find(ids.begin(), ids.end(), attachment->body) - ids.begin()));
    moving.push_back({attachment->body, &scene.body(attachment->body).model()});
  }
  layout.moving_count = static_cast<int>(moving.size());
  auto view_index = [&](EntityId id) {
    return static_cast<std::uint32_t>(std::find(ids.begin(), ids.end(), id) - ids.begin());
  };

  auto add_key = [&](EntityId first, EntityId second) {
    out.keys.push_back({static_cast<int>(out.pairs.size()), 0, first.value(), second.value()});
  };
  auto close_key = [&] { out.keys.back().end = static_cast<int>(out.pairs.size()); };
  for (std::size_t m = 0; m < moving.size(); ++m) {
    bool const target = attachment.has_value() && moving[m].entity == attachment->body;
    for (EntityId id : scene.entityIds()) {
      if (attachment.has_value() && id == attachment->body) {
        continue;
      }
      BodyInstance const& obstacle = scene.body(id);
      add_key(moving[m].entity, id);
      for (std::size_t i = 0; i < moving[m].model->geometryCount(); ++i) {
        Geometry const& geometry = moving[m].model->geometry(i);
        for (std::size_t j = 0; j < obstacle.model().geometryCount(); ++j) {
          Geometry const& other = obstacle.model().geometry(j);
          if (!supports_collision_pair(geometry.type(), other.type())) {
            continue;
          }
          bool const plane = other.type() == geometry_type_e::plane;
          if (geometry.type() != geometry_type_e::dsf_vert ||
              (!plane && other.type() != geometry_type_e::dsf_vert)) {
            throw std::invalid_argument(
                "CUDA motion collisions need DSF moving bodies and DSF or plane obstacles");
          }
          cuda_query_t query;
          query.kind = cuda_query_kind_e::contact;
          query.first = out.moving_view[m];
          query.geometry_first = static_cast<std::uint32_t>(i);
          query.second = view_index(id);
          query.geometry_second = static_cast<std::uint32_t>(j);
          float feasibility = target ? -pack_scalar(config.target_collision_tol) : 0.f;
          if (plane) {
            auto const& surface = static_cast<PlaneGeometry const&>(other);
            Vector3 const normal = surface.normal(obstacle.frameFromBody());
            query.kind = cuda_query_kind_e::ground;
            query.second = query.geometry_second = 0;
            for (int k = 0; k < 3; ++k) {
              query.direction[k] = pack_scalar(normal[k]);
            }
            query.bound = pack_scalar(normal.dot(surface.center(obstacle.frameFromBody())));
            feasibility = pack_scalar(config.plane_feasibility_margin);
          }
          out.pairs.push_back({static_cast<int>(m), -1, static_cast<int>(out.keys.size()) - 1,
                               target, static_cast<int>(i), static_cast<int>(j), feasibility});
          out.queries.push_back(query);
        }
      }
      close_key();
    }
  }
  for (collision_body_pair_t const& pair : robot.self_collision_pairs) {
    auto slot = [&](EntityId entity) {
      for (std::size_t m = 0; m < moving.size(); ++m) {
        if (moving[m].entity == entity) {
          return static_cast<int>(m);
        }
      }
      throw std::invalid_argument("CUDA motion self pair names an unknown body");
    };
    int const a = slot(pair.first), b = slot(pair.second);
    add_key(pair.first, pair.second);
    for (std::size_t i = 0; i < moving[a].model->geometryCount(); ++i) {
      for (std::size_t j = 0; j < moving[b].model->geometryCount(); ++j) {
        Geometry const& first = moving[a].model->geometry(i);
        Geometry const& second = moving[b].model->geometry(j);
        if (!supports_collision_pair(first.type(), second.type())) {
          continue;
        }
        if (first.type() != geometry_type_e::dsf_vert ||
            second.type() != geometry_type_e::dsf_vert) {
          throw std::invalid_argument("CUDA motion self pairs need DSF bodies");
        }
        cuda_query_t query;
        query.kind = cuda_query_kind_e::contact;
        query.first = out.moving_view[a];
        query.geometry_first = static_cast<std::uint32_t>(i);
        query.second = out.moving_view[b];
        query.geometry_second = static_cast<std::uint32_t>(j);
        out.pairs.push_back({a, b, static_cast<int>(out.keys.size()) - 1, 0, static_cast<int>(i),
                             static_cast<int>(j), 0.f});
        out.queries.push_back(query);
      }
    }
    close_key();
  }
  return out;
}

} // namespace stacking_core::cuda_detail
