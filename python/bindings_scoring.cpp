#include "bindings_common.hpp"

#include <stacking_core/scoring.hpp>

#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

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
    "score_map",
    [](VectorX x, VectorX y, RowMatrixX surface,
       std::vector<std::tuple<IndexVector, IndexVector, VectorX>> const &kernels,
       Scalar contact_tolerance, RowMatrixX insets,
       std::array<Scalar, 11> const &wall, MaskMatrix occupied, VectorX floor_x,
       VectorX floor_y, RowMatrixX footprints, RowMatrixX2 previous,
       std::vector<RowMatrixX2> polygons, Scalar gap, Scalar length,
       RowMatrixX planar_bias, std::array<Scalar, 6> const &weights,
       std::optional<std::tuple<Scalar, Scalar, std::int64_t, Scalar, Scalar>> const &normalization) {
      score_map_input_t input;
      input.x = std::move(x);
      input.y = std::move(y);
      input.surface = std::move(surface);
      for (auto const &[rows, columns, bottom] : kernels) {
        input.kernels.push_back({rows, columns, bottom});
      }
      input.contact_tolerance = contact_tolerance;
      input.insets = std::move(insets);
      input.wall = {{wall[0], wall[1]}, {wall[2], wall[3]}, wall[4], wall[5],
                    {wall[6], wall[7]}, {wall[8], wall[9]}, wall[10]};
      input.occupied = std::move(occupied);
      input.floor_x = std::move(floor_x);
      input.floor_y = std::move(floor_y);
      input.footprints = std::move(footprints);
      input.previous = std::move(previous);
      input.polygons = std::move(polygons);
      input.gap = gap;
      input.length = length;
      input.planar_bias = std::move(planar_bias);
      input.weights = {weights[0], weights[1], weights[2], weights[3], weights[4], weights[5]};
      if (normalization) {
        auto const &[h_min, h_span, max_unfilled, score_min, score_span] = *normalization;
        input.normalization = score_normalization_t {h_min, h_span, max_unfilled, score_min, score_span};
      }
      score_map_t result;
      {
        nb::gil_scoped_release release;
        result = score_map(input);
      }
      nb::dict out;
      out["valid"] = std::move(result.valid);
      out["candidate_mask"] = std::move(result.candidate_mask);
      out["scores"] = std::move(result.scores);
      out["height_term"] = std::move(result.height_term);
      out["support_likelihood"] = std::move(result.support);
      out["fill_area"] = std::move(result.fill_area);
      out["target_boundary"] = std::move(result.target_boundary);
      out["planar_bias"] = std::move(result.planar_bias);
      out["previous_action_distance"] = std::move(result.distance);
      out["placement_height"] = std::move(result.placement_height);
      out["orientation_index"] = std::move(result.orientation);
      nb::dict columns;
      columns["xy"] = std::move(result.candidate_xy);
      columns["score"] = std::move(result.candidate_score);
      columns["height"] = std::move(result.candidate_height);
      columns["support_likelihood"] = std::move(result.candidate_support);
      columns["placement_height"] = std::move(result.candidate_placement);
      columns["orientation_index"] = std::move(result.candidate_orientation);
      columns["target_boundary"] = std::move(result.candidate_boundary);
      columns["normalized_score"] = std::move(result.candidate_normalized);
      out["columns"] = columns;
      auto const &n = result.normalization;
      out["normalization"] = nb::make_tuple(n.h_min, n.h_span, n.max_unfilled, n.score_min, n.score_span);
      return out;
    },
    nb::arg("x"), nb::arg("y"), nb::arg("surface"), nb::arg("kernels"),
    nb::arg("contact_tolerance"), nb::arg("insets"), nb::arg("wall"),
    nb::arg("occupied"), nb::arg("floor_x"), nb::arg("floor_y"), nb::arg("footprints"),
    nb::arg("previous"), nb::arg("polygons"), nb::arg("gap"), nb::arg("length"),
    nb::arg("planar_bias"), nb::arg("weights"), nb::arg("normalization").none(),
    "Planar score map with every anchor connected; see scoring.hpp.");
  module.def(
    "peak_excursion", &peak_excursion,
    nb::arg("initial"), nb::arg("poses"), nb::arg("rotation_weight"),
    nb::call_guard<nb::gil_scoped_release>(),
    "Peak translation + weighted rotation excursion over a pose history.");
}

}  // namespace stacking_core::python
