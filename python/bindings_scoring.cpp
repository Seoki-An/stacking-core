#include "bindings_common.hpp"

#include <stacking_core/scoring.hpp>

#include <nanobind/stl/tuple.h>

namespace nb = nanobind;

namespace stacking_core::python {

void bind_scoring(nb::module_ &module) {
  using namespace stacking_core::scoring;

  module.def(
    "kernel_support_at_cells",
    [](Eigen::Ref<RowMatrixX const> const &surface, IndexVector const &row_offsets,
       IndexVector const &column_offsets, VectorX const &bottom_height,
       Scalar contact_tolerance, Eigen::Ref<IndexVector const> const &rows,
       Eigen::Ref<IndexVector const> const &columns) {
      cell_support_t result = kernel_support_at_cells(
        surface, support_kernel_t {row_offsets, column_offsets, bottom_height},
        contact_tolerance, rows, columns);
      return std::make_tuple(
        std::move(result.support), std::move(result.contact_height),
        std::move(result.placement_height));
    },
    nb::arg("surface"), nb::arg("row_offsets"), nb::arg("column_offsets"),
    nb::arg("bottom_height"), nb::arg("contact_tolerance"), nb::arg("rows"),
    nb::arg("columns"), nb::call_guard<nb::gil_scoped_release>(),
    "Return (support, contact_height, placement_height) of a bottom-height "
    "kernel resting on a height map at each anchor cell.");
  module.def(
    "convex_polygon_distances", &convex_polygon_distances,
    nb::arg("previous"), nb::arg("candidate"), nb::arg("translations"),
    nb::call_guard<nb::gil_scoped_release>(),
    "Distance between convex XY polygons at candidate translations.");
  module.def(
    "convex_union_contains", &convex_union_contains,
    nb::arg("points"), nb::arg("normals"), nb::arg("offsets"),
    nb::arg("component_ends"), nb::arg("tolerance"),
    nb::call_guard<nb::gil_scoped_release>(),
    "Membership of points in a union of convex half-space components.");
  module.def(
    "peak_excursion", &peak_excursion,
    nb::arg("initial"), nb::arg("poses"), nb::arg("rotation_weight"),
    nb::call_guard<nb::gil_scoped_release>(),
    "Peak translation + weighted rotation excursion over a pose history.");
}

}  // namespace stacking_core::python
