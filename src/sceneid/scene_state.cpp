#include "scene_state.hpp"

#include <unordered_map>
#include <utility>
#include <vector>

namespace stacking_core::sceneid_detail {

std::shared_ptr<SceneSnapshot const> posed_snapshot(
  sceneid_problem_t const& problem, std::span<pose_t const> poses,
  bool zero_stone_motion) {
  std::unordered_map<EntityId, std::size_t> stone_index;
  for (std::size_t i = 0; i < problem.stones.size(); ++i) {
    stone_index.emplace(problem.stones[i].entity, i);
  }
  SceneSnapshot const& source = problem.scene.snapshot();
  std::vector<BodyInstance> bodies;
  bodies.reserve(source.bodyCount());
  for (std::size_t i = 0; i < source.bodyCount(); ++i) {
    BodyInstance body = source.body(i);
    auto const iter = stone_index.find(body.id());
    if (iter != stone_index.end()) {
      body.setFrameFromBody(poses[iter->second]);
      if (zero_stone_motion) body.setMotion(motion_t {});
    }
    bodies.push_back(std::move(body));
  }
  return std::make_shared<SceneSnapshot>(scene_snapshot_config_t {
    .frame = source.frame(),
    .bodies = std::move(bodies),
  });
}

} // namespace stacking_core::sceneid_detail
