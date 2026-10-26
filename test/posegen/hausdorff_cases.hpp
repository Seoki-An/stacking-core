#pragma once

#include <stacking_core/posegen.hpp>
#include <array>
#include <memory>
#include <vector>

namespace stacking_core::hausdorff_test {
inline Matrix3X box(Vector3 center, Vector3 half) {
  Matrix3X nodes(3, 8);
  int i = 0;
  for (double x : {-half.x(), half.x()})
    for (double y : {-half.y(), half.y()})
      for (double z : {-half.z(), half.z()})
        nodes.col(i++) = center + Vector3(x, y, z);
  return nodes;
}
inline std::shared_ptr<BodyModel const> model(std::vector<Matrix3X> components) {
  std::vector<geometry_config_t> geometries;
  for (auto &nodes : components) {
    auto id = static_cast<std::uint64_t>(geometries.size());
    geometries.push_back(dsf_vert_geometry_config_t{
        .properties = {.id = GeometryId{id}}, .nodes = nodes, .sharpness = 70});
  }
  return std::make_shared<BodyModel>(body_model_config_t{
      .id = BodyModelId{1}, .inertial = inertial_t{}, .geometries = std::move(geometries)});
}
inline std::array<Matrix3X, 2> arms() {
  // [0,3] x [0,1] and [0,1] x [0,3], each with z in [-1,1].
  return {box({1.5, .5, 0}, {1.5, .5, 1}),
          box({.5, 1.5, 0}, {.5, 1.5, 1})};
}
inline std::shared_ptr<BodyModel const> stone() {
  return model({box({-.1, 0, 0}, {.12, .1, .12}),
                box({.1, .02, 0}, {.1, .08, .12})});
}
struct case_t { Vector3 position; bool contained; unsigned component; };
inline std::array<case_t, 3> cases() {
  return {case_t{{2.1, .4, .1}, true, 0},
          case_t{{.4, 2.1, .1}, true, 1},
          case_t{{1.45, 1.7, .13}, false, 1}};
}
inline BodyInstance body(unsigned id, std::shared_ptr<BodyModel const> model,
                         pose_t pose = {}) {
  return BodyInstance(body_instance_config_t{
      .id = EntityId{id}, .model = std::move(model), .frame_from_body = pose});
}
} // namespace stacking_core::hausdorff_test
