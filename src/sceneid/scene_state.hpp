#pragma once

#include <stacking_core/sceneid/types.hpp>

#include <memory>
#include <span>

namespace stacking_core::sceneid_detail {

[[nodiscard]] std::shared_ptr<SceneSnapshot const> posed_snapshot(
  sceneid_problem_t const& problem, std::span<pose_t const> poses,
  bool zero_stone_motion = false);

} // namespace stacking_core::sceneid_detail
