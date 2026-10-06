#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace stacking_core::sceneid_detail {

struct cuda_scan_point_t {
  double x, y, z;
};

struct cuda_nearest_t {
  std::size_t sample_index;
  double squared_distance;
};

struct cuda_scan_sample_t {
  cuda_scan_point_t body_point;
  std::uint32_t stone_index;
};

struct cuda_scan_pose_t {
  double position[3], orientation[4]; // Quaternion xyzw.
};

struct cuda_scan_workspace_t;

[[nodiscard]] cuda_scan_workspace_t* create_cuda_scan_workspace(
  std::vector<cuda_scan_point_t> const& points,
  std::vector<cuda_scan_sample_t> const& samples,
  double cutoff);
void destroy_cuda_scan_workspace(cuda_scan_workspace_t* workspace) noexcept;
[[nodiscard]] std::vector<cuda_nearest_t> cuda_nearest_samples(
  cuda_scan_workspace_t& workspace,
  std::vector<cuda_scan_pose_t> const& poses);

} // namespace stacking_core::sceneid_detail
