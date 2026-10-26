#pragma once
#include <cmath>
#include <cstdint>

namespace stacking_core {
enum class cuda_query_kind_e : std::uint32_t {
  geometry_support,
  body_support,
  contact,
  // max_i min_u(h_target_i(u) - max_j h_candidate_j(u)); first is target.
  // Requires the whole candidate to fit in one DSF target component.
  hausdorff,
  ground,
  box,
};
enum class cuda_query_status_e : std::uint32_t {
  success,
  invalid_input,
  inactive_job,
  unsupported_geometry,
  nonfinite,
  ill_conditioned,
};
enum class cuda_termination_e : std::uint32_t { converged, iteration_limit, stalled };
struct cuda_direction_config_t {
  int max_iters = 50;
  float dir_tol = 1e-6f, radius_init = 10, subproblem_tol = 0.1f;
  float gain_lower = 0.05f, gain_upper = 0.9f, radius_reduction = 0.25f,
        radius_expansion = 3;
  // A contact query starts from the normal its result slot holds from a
  // previous successful, separated evaluation, for callers whose slots keep
  // their pair across evaluations of nearby poses.
  bool warm_start = false;
};
struct cuda_query_t {
  cuda_query_kind_e kind = cuda_query_kind_e::geometry_support;
  // Indices are relative to the uploaded job's SceneView and body model.
  std::uint32_t job = 0, first = 0, second = 0;
  std::uint32_t geometry_first = 0, geometry_second = 0;
  // For ground, direction is the plane's upward normal. The plane is
  // dot(direction, point) = bound; non-unit normals are normalized internally.
  float direction[3] = {0, 0, 1};
  // Ground plane offset, or oriented box face dot(direction, point) = bound.
  float bound = 0;
};
// success describes finite evaluation, not convergence of an optimized feature.
// Contact/Hausdorff derivatives require a converged direction and a successful
// implicit solve. On ill_conditioned, derivative fields must not be consumed.
struct cuda_query_result_t {
  cuda_query_status_e status = cuda_query_status_e::success;
  cuda_termination_e termination = cuda_termination_e::converged;
  int iters = 0;
  float residual = 0, linear_residual = 0, height = 0, gap = 0;
  float point_first[3] = {}, point_second[3] = {}, normal[3] = {};
  // Row-major matrices; pose columns are [translation_frame, rotation_body]
  // for first, then second. Supports/ground/box use only the first six columns.
  float ds_dx[9] = {};
  float d_point_first[36] = {}, d_point_second[36] = {}, d_normal[36] = {};
  float d_gap[12] = {};
  // Selected local geometry for compound supports/Hausdorff (first wins ties).
  std::uint32_t geometry_first = 0, geometry_second = 0;
};

// A finite contact with an unfinished direction search is not a validated
// separation. Callers that gate physical handoff must check both fields.
[[nodiscard]] inline bool cuda_contact_check_passed(
    cuda_query_result_t const& result) {
  return result.status == cuda_query_status_e::success &&
         result.termination == cuda_termination_e::converged &&
         std::isfinite(result.gap) &&
         std::isfinite(result.residual) &&
         std::isfinite(result.point_first[0]) &&
         std::isfinite(result.point_first[1]) &&
         std::isfinite(result.point_first[2]) &&
         std::isfinite(result.point_second[0]) &&
         std::isfinite(result.point_second[1]) &&
         std::isfinite(result.point_second[2]) &&
         std::isfinite(result.normal[0]) &&
         std::isfinite(result.normal[1]) &&
         std::isfinite(result.normal[2]);
}
} // namespace stacking_core
