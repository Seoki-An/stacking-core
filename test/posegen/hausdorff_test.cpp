#include "hausdorff_cases.hpp"
#include "../../src/posegen/objective.hpp"
#include <cmath>
#include <source_location>
#include <stdexcept>

using namespace stacking_core;
namespace fixture = stacking_core::hausdorff_test;
void require(bool value, std::source_location loc = std::source_location::current()) {
  if (!value)
    throw std::runtime_error("Hausdorff check failed at line " + std::to_string(loc.line()));
}
int main() {
  auto arms = fixture::arms();
  auto target = fixture::body(0, fixture::model({arms[0], arms[1]}));
  auto reversed = fixture::body(0, fixture::model({arms[1], arms[0]}));
  auto horizontal = fixture::body(0, fixture::model({arms[0]}));
  auto vertical = fixture::body(0, fixture::model({arms[1]}));
  auto stone = fixture::stone();
  for (auto const &test : fixture::cases()) {
    pose_t pose{test.position, Quaternion::Identity()};
    auto candidate = fixture::body(1, stone, pose);
    auto feature = posegen_detail::compute_hausdorff(target, candidate, {});
    auto first = posegen_detail::compute_hausdorff(horizontal, candidate, {});
    auto second = posegen_detail::compute_hausdorff(vertical, candidate, {});
    auto best = first.gap > second.gap ? first : second;
    require(std::isfinite(feature.gap) && feature.d_gap.allFinite());
    require(test.contained ? feature.gap > .1 : feature.gap < -.2);
    require((first.gap > second.gap ? 0u : 1u) == test.component);
    require(std::abs(feature.gap - best.gap) < 1e-12);
    require((feature.d_gap - best.d_gap).norm() < 1e-12);
    auto reordered = posegen_detail::compute_hausdorff(reversed, candidate, {});
    require(std::abs(feature.gap - reordered.gap) < 1e-12);
    require((feature.d_gap - reordered.d_gap).norm() < 1e-12);
    // A smooth, uniquely selected target component must supply the derivative.
    if (!test.contained) {
      for (int c = 0; c < 6; ++c) {
        double h = 1e-5;
        auto plus = pose, minus = pose;
        if (c < 3) {
          plus.position[c] += h;
          minus.position[c] -= h;
        } else {
          plus.orientation *= Quaternion(Eigen::AngleAxisd(h, Vector3::Unit(c - 3)));
          minus.orientation *= Quaternion(Eigen::AngleAxisd(-h, Vector3::Unit(c - 3)));
        }
        double gp = posegen_detail::compute_hausdorff(target, fixture::body(1, stone, plus), {}).gap;
        double gm = posegen_detail::compute_hausdorff(target, fixture::body(1, stone, minus), {}).gap;
        require(std::abs((gp - gm) / (2 * h) - feature.d_gap[c]) < 2e-4);
      }
    }
  }
}
