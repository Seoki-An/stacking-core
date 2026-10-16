#pragma once

#include <stacking_core/sceneid/types.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace stacking_core::sceneid_detail {

struct sample_t {
  Vector3 point;
  std::size_t stone_index;
  std::size_t sample_index;
};

struct nearest_t {
  std::size_t sample_index;
  Scalar squared_distance;
};

// Hash grid of cutoff-sized cells. A query visits the 27 cells around a
// point, which hold every sample within the cutoff. Cells are slightly wider
// than the cutoff so rounding and tie tolerances cannot drop a candidate.
// The point's own cell comes first, and a cell whose box is farther than
// bound(), a squared distance, is skipped.
class SampleGrid {
public:
  SampleGrid(std::span<sample_t const> samples, Scalar cutoff);

  template <class Bound, class Visit>
  void visit(Vector3 const& point, Bound&& bound, Visit&& visit) const {
    cell_t const center = cell(point);
    Vector3 const low = point - width_ * Vector3 {
      static_cast<Scalar>(center[0]), static_cast<Scalar>(center[1]),
      static_cast<Scalar>(center[2])};
    Vector3 const high = Vector3::Constant(width_) - low;
    constexpr std::int64_t offsets[] = {0, -1, 1};
    for (std::int64_t x : offsets) {
      for (std::int64_t y : offsets) {
        for (std::int64_t z : offsets) {
          std::int64_t const offset[] = {x, y, z};
          Scalar box = 0.0;
          for (int k = 0; k < 3; ++k) {
            Scalar const gap = offset[k] < 0 ? low[k] :
                               offset[k] > 0 ? high[k] : 0.0;
            box += gap * gap;
          }
          if (box > bound() * (1.0 + 1e-6)) continue;
          auto const iter = cells_.find(
            {center[0] + x, center[1] + y, center[2] + z});
          if (iter == cells_.end()) continue;
          for (std::size_t index : iter->second) visit(index);
        }
      }
    }
  }

private:
  using cell_t = std::array<std::int64_t, 3>;
  struct cell_hash_t {
    std::size_t operator()(cell_t const& cell) const noexcept;
  };

  [[nodiscard]] cell_t cell(Vector3 const& point) const {
    return {static_cast<std::int64_t>(std::floor(point.x() / width_)),
            static_cast<std::int64_t>(std::floor(point.y() / width_)),
            static_cast<std::int64_t>(std::floor(point.z() / width_))};
  }

  Scalar width_;
  std::unordered_map<cell_t, std::vector<std::size_t>, cell_hash_t> cells_;
};

[[nodiscard]] Scalar huber(Scalar value, Scalar delta);

[[nodiscard]] inline Scalar translation_sigma(
  sceneid_config_t const& config, sceneid_stone_t const& stone) {
  return stone.translation_sigma.value_or(config.translation_sigma);
}

[[nodiscard]] inline Scalar rotation_sigma(
  sceneid_config_t const& config, sceneid_stone_t const& stone) {
  return stone.rotation_sigma.value_or(config.rotation_sigma);
}

[[nodiscard]] std::vector<pose_t> validate_and_resolve_poses(
  sceneid_problem_t const& problem,
  sceneid_config_t const& config,
  std::span<pose_t const> poses);

[[nodiscard]] std::vector<sample_t> prepare_samples(
  sceneid_problem_t const& problem,
  std::span<pose_t const> poses);

[[nodiscard]] sceneid_scan_evaluation_t reduce_scan_matches(
  sceneid_problem_t const& problem,
  sceneid_config_t const& config,
  std::span<sample_t const> samples,
  std::span<nearest_t const> nearest);

} // namespace stacking_core::sceneid_detail
