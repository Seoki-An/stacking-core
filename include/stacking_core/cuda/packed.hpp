#pragma once

#include <cstdint>
#include <type_traits>

namespace stacking_core {

// Transfer types contain no Eigen objects, ownership, or CUDA runtime types.
// All transforms are scalar-last [x,y,z,qx,qy,qz,qw]; matrices are row-major.
enum class cuda_status_e : std::uint32_t {
  inactive,
  ready,
  capacity_overflow,
  unsupported_input,
};
enum class cuda_resource_e : std::uint32_t {
  none,
  bodies,
  geometries,
  dsf_nodes,
  pairs,
  contacts,
  incidences,
};
enum class cuda_geometry_e : std::uint32_t { point, plane, dsf_vert };

struct cuda_pose_t {
  float value[7] = {0, 0, 0, 0, 0, 0, 1};
};
struct cuda_bounds_t {
  // 0 = empty, 1 = finite, 2 = unbounded. Nonfinite bounds carry no coordinates.
  std::uint32_t kind = 0;
  float min[3] = {}, max[3] = {};
};
struct cuda_model_t {
  std::uint64_t id = 0;
  std::uint32_t has_inertial = 0;
  float mass = 0;
  cuda_pose_t body_from_inertial;
  float inertia[9] = {};
  cuda_bounds_t bounds;
};
struct cuda_geometry_t {
  std::uint64_t id = 0;
  cuda_geometry_e kind = cuda_geometry_e::point;
  cuda_pose_t body_from_geometry;
  cuda_bounds_t bounds;
  float friction = 0, epsilon = 0, coefficient_threshold = 0;
  std::int32_t sharpness = 0;
  std::uint32_t node_offset = 0, node_count = 0, node_stride = 0;
};
struct cuda_body_t {
  std::uint64_t entity = 0;
  std::uint32_t active = 0, model = 0, mobility = 0, tags = 0;
  std::uint32_t geometry_offset = 0, geometry_count = 0;
  cuda_pose_t frame_from_body;
  float linear[3] = {}, angular[3] = {};
};
struct cuda_geometry_instance_t {
  std::uint32_t active = 0, body = 0, geometry = 0;
};
struct cuda_job_t {
  std::uint64_t request_id = 0, frame = 0;
  cuda_status_e status = cuda_status_e::inactive;
  cuda_resource_e resource = cuda_resource_e::none;
  std::uint64_t required = 0, capacity = 0;
  std::uint32_t body_count = 0, geometry_count = 0;
  std::uint32_t pair_count = 0, contact_count = 0, incidence_count = 0;
};
// Base topology storage. Numerical/derivative arrays are added with the kernels
// that own them; these are not yet complete force or collision workspaces.
struct cuda_pair_t {
  std::uint32_t first = 0, second = 0;
};
struct cuda_contact_t {
  std::uint32_t first = 0, second = 0;
};
struct cuda_incidence_t {
  std::uint32_t body = 0, contact = 0;
};

static_assert(std::is_trivially_copyable_v<cuda_job_t>);
static_assert(std::is_trivially_copyable_v<cuda_body_t>);
static_assert(std::is_trivially_copyable_v<cuda_geometry_t>);

} // namespace stacking_core
