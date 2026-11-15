#pragma once

#include <stacking_core/types.hpp>

#include <optional>
#include <vector>

namespace stacking_core::scoring {

using RowMatrixX = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowMatrixX2 = Eigen::Matrix<Scalar, Eigen::Dynamic, 2, Eigen::RowMajor>;
using RowMatrixX3 = Eigen::Matrix<Scalar, Eigen::Dynamic, 3, Eigen::RowMajor>;
using VectorX = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
using IndexVector = Eigen::Matrix<std::int64_t, Eigen::Dynamic, 1>;
using MaskVector = Eigen::Matrix<bool, Eigen::Dynamic, 1>;
using MaskMatrix = Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using IndexMatrix = Eigen::Matrix<std::int64_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// Bottom-height kernel: sample k reads surface[row + row_offsets[k],
// column + column_offsets[k]] and compares it with bottom_height[k].
struct support_kernel_t {
  IndexVector row_offsets;
  IndexVector column_offsets;
  VectorX bottom_height;
};

// Per anchor cell. Cells whose kernel leaves the map or meets a non-finite
// height are uncovered and report NaN in every field.
struct cell_support_t {
  VectorX support;           // fraction of kernel samples in contact
  VectorX contact_height;    // mean surface height of the contact samples
  VectorX placement_height;  // max(surface - bottom) over the kernel
};

// Rest a kernel on a height map at each anchor cell. Samples within
// contact_tolerance of the resting clearance count as contacts.
cell_support_t kernel_support_at_cells(
  Eigen::Ref<RowMatrixX const> const& surface,
  support_kernel_t const& kernel,
  Scalar contact_tolerance,
  Eigen::Ref<IndexVector const> const& rows,
  Eigen::Ref<IndexVector const> const& columns);

// Euclidean distance between two convex XY polygons when the candidate is
// translated by each row of translations; zero when they overlap.
VectorX convex_polygon_distances(
  Eigen::Ref<RowMatrixX2 const> const& previous,
  Eigen::Ref<RowMatrixX2 const> const& candidate,
  Eigen::Ref<RowMatrixX2 const> const& translations);

// Point membership in a union of convex components. Component c owns the
// half-spaces normals.row(f) . p <= offsets(f) + tolerance for
// f in [component_ends(c - 1), component_ends(c)).
MaskVector convex_union_contains(
  Eigen::Ref<RowMatrixX3 const> const& points,
  Eigen::Ref<RowMatrixX3 const> const& normals,
  Eigen::Ref<VectorX const> const& offsets,
  Eigen::Ref<IndexVector const> const& component_ends,
  Scalar tolerance);

// Peak excursion of a body over a pose history [x, y, z, qx, qy, qz, qw]:
// max_t |p_t - p_0| + rotation_weight * angle(q_t, q_0). Returns infinity
// for an empty history, a non-finite value, or a zero quaternion.
Scalar peak_excursion(
  Eigen::Ref<VectorX const> const& initial,
  Eigen::Ref<RowMatrixX const> const& poses,
  Scalar rotation_weight);

// Target wall XY bounds at its base and how they narrow with height.
struct target_wall_t {
  Scalar lower[2], upper[2];  // base bounds, before stone insets and margin
  Scalar base_z, height;
  Scalar lower_slope[2], upper_slope[2];  // tangents of the taper angles
  Scalar margin;
};

struct score_weights_t {
  Scalar height, support, fill_area, target_boundary, planar_bias, distance;
};

// A reference fixed by an earlier map, so later scores are comparable.
struct score_normalization_t {
  Scalar h_min, h_span;
  std::int64_t max_unfilled;
  Scalar score_min, score_span;
};

// One planar score map whose every anchor is connected: each orientation k
// rests kernels[k] on the surface at the anchors inside the target, and each
// cell keeps its best-scoring orientation. Bounds rows are (x0, y0, x1, y1).
struct score_map_input_t {
  VectorX x, y;           // anchor grid columns and rows
  RowMatrixX surface;     // support surface, rows x columns
  std::vector<support_kernel_t> kernels;
  Scalar contact_tolerance;
  RowMatrixX insets;      // orientations x 4: footprint inset from the wall
  target_wall_t wall;
  // Unfilled active-floor cells under each scaled footprint; no floor when empty.
  MaskMatrix occupied;
  VectorX floor_x, floor_y;
  RowMatrixX footprints;  // orientations x 4
  // Soft distance penalty to the previous footprint; none when empty.
  RowMatrixX2 previous;
  std::vector<RowMatrixX2> polygons;  // one per orientation
  Scalar gap, length;
  RowMatrixX planar_bias;
  score_weights_t weights;
  std::optional<score_normalization_t> normalization;
};

// Per-cell maps hold the winning orientation's terms (NaN or -1 elsewhere).
// Candidates are every scored (orientation, cell), orientation-major.
struct score_map_t {
  MaskMatrix valid, candidate_mask;
  RowMatrixX scores, height_term, support, fill_area, target_boundary,
    planar_bias, distance, placement_height;
  IndexMatrix orientation;
  RowMatrixX2 candidate_xy;
  VectorX candidate_score, candidate_height, candidate_support,
    candidate_placement, candidate_boundary, candidate_normalized;
  IndexVector candidate_orientation;
  score_normalization_t normalization;
};

score_map_t score_map(score_map_input_t const& input);

}  // namespace stacking_core::scoring
