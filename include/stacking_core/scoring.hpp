#pragma once

#include <stacking_core/types.hpp>

namespace stacking_core::scoring {

using RowMatrixX = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowMatrixX2 = Eigen::Matrix<Scalar, Eigen::Dynamic, 2, Eigen::RowMajor>;
using RowMatrixX3 = Eigen::Matrix<Scalar, Eigen::Dynamic, 3, Eigen::RowMajor>;
using VectorX = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
using IndexVector = Eigen::Matrix<std::int64_t, Eigen::Dynamic, 1>;
using MaskVector = Eigen::Matrix<bool, Eigen::Dynamic, 1>;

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

}  // namespace stacking_core::scoring
