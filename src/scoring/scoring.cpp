#include <stacking_core/scoring.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace stacking_core::scoring {
namespace {

constexpr Scalar nan = std::numeric_limits<Scalar>::quiet_NaN();
constexpr Scalar inf = std::numeric_limits<Scalar>::infinity();

using Point2 = Eigen::Matrix<Scalar, 2, 1>;

Scalar cross(Point2 const& o, Point2 const& a, Point2 const& b) {
  return (a.x() - o.x()) * (b.y() - o.y()) - (a.y() - o.y()) * (b.x() - o.x());
}

// Counterclockwise hull vertices without collinear points (Andrew's chain).
std::vector<Point2> convex_hull(std::vector<Point2> points) {
  std::sort(points.begin(), points.end(), [](Point2 const& a, Point2 const& b) {
    return a.x() < b.x() || (a.x() == b.x() && a.y() < b.y());
  });
  points.erase(std::unique(points.begin(), points.end()), points.end());
  if (points.size() < 3) {
    return points;
  }
  std::vector<Point2> hull(2 * points.size());
  std::size_t count = 0;
  for (auto const& point : points) {
    while (count >= 2 && cross(hull[count - 2], hull[count - 1], point) <= 0) {
      --count;
    }
    hull[count++] = point;
  }
  for (std::size_t i = points.size() - 1, lower = count + 1; i-- > 0;) {
    while (count >= lower && cross(hull[count - 2], hull[count - 1], points[i]) <= 0) {
      --count;
    }
    hull[count++] = points[i];
  }
  hull.resize(count - 1);
  return hull;
}

// Projection interval of a closed polygon on each separating axis.
void project(
  Eigen::Ref<RowMatrixX2 const> const& polygon,
  RowMatrixX2 const& axes,
  VectorX& lower,
  VectorX& upper) {
  lower.setConstant(axes.rows(), inf);
  upper.setConstant(axes.rows(), -inf);
  for (Eigen::Index a = 0; a < axes.rows(); ++a) {
    for (Eigen::Index i = 0; i < polygon.rows(); ++i) {
      Scalar const value = polygon(i, 0) * axes(a, 0) + polygon(i, 1) * axes(a, 1);
      lower(a) = std::min(lower(a), value);
      upper(a) = std::max(upper(a), value);
    }
  }
}

// numpy's minimum and maximum propagate NaN.
Scalar nan_min(Scalar a, Scalar b) {
  return std::isnan(a) || std::isnan(b) ? nan : std::min(a, b);
}
Scalar nan_max(Scalar a, Scalar b) {
  return std::isnan(a) || std::isnan(b) ? nan : std::max(a, b);
}

// Python's max(a, b) keeps a unless b is larger, so a NaN a survives.
Scalar python_max(Scalar a, Scalar b) {
  return b > a ? b : a;
}

Scalar clip(Scalar value, Scalar lower, Scalar upper) {
  return std::isnan(value) ? value : std::min(std::max(value, lower), upper);
}

// numpy.searchsorted on ascending values; NaN sorts last.
std::int64_t search_sorted(VectorX const& sorted, Scalar value, bool right) {
  if (std::isnan(value)) {
    return sorted.size();
  }
  auto const* begin = sorted.data();
  auto const* end = begin + sorted.size();
  return (right ? std::upper_bound(begin, end, value) : std::lower_bound(begin, end, value)) - begin;
}

// target_boundary_proximity: 0 at the center of the bounds, 1 at or past an edge.
Scalar boundary_proximity(Scalar const xy[2], Scalar const lower[2], Scalar const upper[2]) {
  bool valid = true;
  for (int a = 0; a < 2; ++a) {
    valid = valid && !(upper[a] <= lower[a] || xy[a] < lower[a] || xy[a] > upper[a]);
  }
  Scalar peak = 0;
  for (int a = 0; a < 2; ++a) {
    Scalar const center = 0.5 * (lower[a] + upper[a]);
    Scalar const half = 0.5 * (upper[a] - lower[a]);
    Scalar const normalized = valid ? (xy[a] - center) / half : 0.;
    peak = a == 0 ? std::abs(normalized) : nan_max(peak, std::abs(normalized));
  }
  return clip(peak, 0., 1.);
}

}  // namespace

cell_support_t kernel_support_at_cells(
  Eigen::Ref<RowMatrixX const> const& surface,
  support_kernel_t const& kernel,
  Scalar contact_tolerance,
  Eigen::Ref<IndexVector const> const& rows,
  Eigen::Ref<IndexVector const> const& columns) {
  Eigen::Index const count = rows.size();
  Eigen::Index const samples = kernel.row_offsets.size();
  if (columns.size() != count) {
    throw std::invalid_argument("rows and columns must have the same length");
  }
  if (kernel.column_offsets.size() != samples || kernel.bottom_height.size() != samples) {
    throw std::invalid_argument("kernel offsets and bottom heights must align");
  }
  cell_support_t result {
    VectorX::Constant(count, nan), VectorX::Constant(count, nan), VectorX::Constant(count, nan)};
  if (samples == 0) {
    return result;
  }
  Scalar const tol = std::max(contact_tolerance, Scalar {0});
  auto sample = [&](Eigen::Index cell, Eigen::Index k, Scalar& value) {
    std::int64_t const row = rows(cell) + kernel.row_offsets(k);
    std::int64_t const column = columns(cell) + kernel.column_offsets(k);
    if (row < 0 || column < 0 || row >= surface.rows() || column >= surface.cols()) {
      return false;
    }
    value = surface(row, column);
    return std::isfinite(value);
  };
  for (Eigen::Index i = 0; i < count; ++i) {
    Scalar placement = -inf;
    Scalar value = 0;
    bool covered = true;
    for (Eigen::Index k = 0; k < samples && covered; ++k) {
      covered = sample(i, k, value);
      placement = std::max(placement, value - kernel.bottom_height(k));
    }
    if (!covered) {
      continue;
    }
    Eigen::Index contacts = 0;
    Scalar height = 0;
    for (Eigen::Index k = 0; k < samples; ++k) {
      sample(i, k, value);
      if (value - kernel.bottom_height(k) >= placement - tol) {
        ++contacts;
        height += value;
      }
    }
    result.support(i) = static_cast<Scalar>(contacts) / static_cast<Scalar>(samples);
    result.contact_height(i) = height / static_cast<Scalar>(contacts);
    result.placement_height(i) = placement;
  }
  return result;
}

VectorX convex_polygon_distances(
  Eigen::Ref<RowMatrixX2 const> const& previous,
  Eigen::Ref<RowMatrixX2 const> const& candidate,
  Eigen::Ref<RowMatrixX2 const> const& translations) {
  Eigen::Index const m = previous.rows();
  Eigen::Index const n = candidate.rows();
  VectorX distances = VectorX::Zero(translations.rows());
  if (translations.rows() == 0) {
    return distances;
  }
  if (m < 3 || n < 3) {
    throw std::invalid_argument("polygons need at least three vertices");
  }
  // Separating axes: edge normals of both polygons.
  RowMatrixX2 axes(m + n, 2);
  for (Eigen::Index i = 0; i < m; ++i) {
    Eigen::Index const next = (i + 1) % m;
    axes.row(i) << -(previous(next, 1) - previous(i, 1)), previous(next, 0) - previous(i, 0);
  }
  for (Eigen::Index i = 0; i < n; ++i) {
    Eigen::Index const next = (i + 1) % n;
    axes.row(m + i) << -(candidate(next, 1) - candidate(i, 1)), candidate(next, 0) - candidate(i, 0);
  }
  VectorX a_lower, a_upper, b_lower, b_upper;
  project(previous, axes, a_lower, a_upper);
  project(candidate, axes, b_lower, b_upper);

  std::vector<Point2> boundary;
  for (Eigen::Index t = 0; t < translations.rows(); ++t) {
    bool separated = false;
    for (Eigen::Index a = 0; a < axes.rows() && !separated; ++a) {
      Scalar const offset = translations(t, 0) * axes(a, 0) + translations(t, 1) * axes(a, 1);
      separated = b_lower(a) + offset > a_upper(a) + 1e-12
        || b_upper(a) + offset < a_lower(a) - 1e-12;
    }
    if (!separated) {
      continue;
    }
    if (boundary.empty()) {
      // The gap is the distance from the translation to the Minkowski
      // difference previous - candidate, whose hull has at most m + n edges.
      std::vector<Point2> differences;
      differences.reserve(static_cast<std::size_t>(m * n));
      for (Eigen::Index i = 0; i < m; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
          differences.emplace_back(previous(i, 0) - candidate(j, 0), previous(i, 1) - candidate(j, 1));
        }
      }
      boundary = convex_hull(std::move(differences));
    }
    Scalar best = inf;
    for (std::size_t k = 0; k < boundary.size(); ++k) {
      Point2 const& start = boundary[k];
      Point2 const& end = boundary[(k + 1) % boundary.size()];
      Scalar const ex = end.x() - start.x();
      Scalar const ey = end.y() - start.y();
      Scalar dx = translations(t, 0) - start.x();
      Scalar dy = translations(t, 1) - start.y();
      Scalar const fraction = std::clamp((dx * ex + dy * ey) / (ex * ex + ey * ey), Scalar {0}, Scalar {1});
      dx -= fraction * ex;
      dy -= fraction * ey;
      best = std::min(best, dx * dx + dy * dy);
    }
    distances(t) = std::sqrt(best);
  }
  return distances;
}

MaskVector convex_union_contains(
  Eigen::Ref<RowMatrixX3 const> const& points,
  Eigen::Ref<RowMatrixX3 const> const& normals,
  Eigen::Ref<VectorX const> const& offsets,
  Eigen::Ref<IndexVector const> const& component_ends,
  Scalar tolerance) {
  if (offsets.size() != normals.rows()) {
    throw std::invalid_argument("each plane needs one normal and one offset");
  }
  if (component_ends.size() == 0 || component_ends(component_ends.size() - 1) != normals.rows()) {
    throw std::invalid_argument("component ends must cover every plane");
  }
  MaskVector inside = MaskVector::Constant(points.rows(), false);
  for (Eigen::Index i = 0; i < points.rows(); ++i) {
    Scalar const x = points(i, 0), y = points(i, 1), z = points(i, 2);
    Eigen::Index start = 0;
    for (Eigen::Index c = 0; c < component_ends.size() && !inside(i); ++c) {
      Eigen::Index const end = component_ends(c);
      bool in = true;
      for (Eigen::Index f = start; f < end && in; ++f) {
        // A NaN comparison is false, so non-finite points are outside.
        in = normals(f, 0) * x + normals(f, 1) * y + normals(f, 2) * z <= offsets(f) + tolerance;
      }
      inside(i) = in;
      start = end;
    }
  }
  return inside;
}

Scalar peak_excursion(
  Eigen::Ref<VectorX const> const& initial,
  Eigen::Ref<RowMatrixX const> const& poses,
  Scalar rotation_weight) {
  if (initial.size() != 7 || poses.cols() != 7) {
    throw std::invalid_argument("poses must be [x, y, z, qx, qy, qz, qw]");
  }
  if (poses.rows() == 0 || !poses.allFinite()) {
    return inf;
  }
  Eigen::Matrix<Scalar, 4, 1> const reference = initial.tail<4>() / initial.tail<4>().norm();
  Scalar peak = -inf;
  for (Eigen::Index t = 0; t < poses.rows(); ++t) {
    Eigen::Matrix<Scalar, 4, 1> const q = poses.row(t).tail<4>().transpose();
    Scalar const norm = q.norm();
    if (norm == 0) {
      return inf;
    }
    Scalar const translation = (poses.row(t).head<3>().transpose() - initial.head<3>()).norm();
    Scalar const angle = 2 * std::acos(std::clamp(std::abs((q / norm).dot(reference)), Scalar {0}, Scalar {1}));
    peak = std::max(peak, translation + rotation_weight * angle);
  }
  return peak;
}

score_map_t score_map(score_map_input_t const& in) {
  Eigen::Index const rows = in.y.size();
  Eigen::Index const columns = in.x.size();
  std::size_t const orientations = in.kernels.size();
  bool const floor = in.occupied.size() > 0;
  bool const distance = in.previous.rows() > 0;
  if (in.surface.rows() != rows || in.surface.cols() != columns
      || in.planar_bias.rows() != rows || in.planar_bias.cols() != columns) {
    throw std::invalid_argument("surface and planar bias must match the anchor grid");
  }
  if (in.insets.rows() != static_cast<Eigen::Index>(orientations) || in.insets.cols() != 4) {
    throw std::invalid_argument("each orientation needs one inset row");
  }
  if (floor && (in.footprints.rows() != static_cast<Eigen::Index>(orientations)
                || in.footprints.cols() != 4 || in.occupied.rows() != in.floor_y.size()
                || in.occupied.cols() != in.floor_x.size())) {
    throw std::invalid_argument("floor occupancy needs its grid and one footprint per orientation");
  }
  if (distance && in.polygons.size() != orientations) {
    throw std::invalid_argument("the distance penalty needs one polygon per orientation");
  }
  auto const& wall = in.wall;
  score_map_t out;
  out.valid = MaskMatrix::Constant(rows, columns, false);
  out.candidate_mask = MaskMatrix::Constant(rows, columns, false);
  for (auto* map : {&out.scores, &out.height_term, &out.support, &out.fill_area,
                    &out.target_boundary, &out.planar_bias, &out.distance, &out.placement_height}) {
    map->setConstant(rows, columns, nan);
  }
  out.orientation = IndexMatrix::Constant(rows, columns, -1);

  // Anchors inside the inset target, orientation-major then row-major.
  std::vector<std::int64_t> cell_rows, cell_columns, cell_orientations;
  std::vector<Eigen::Index> starts(orientations + 1, 0);
  for (std::size_t k = 0; k < orientations; ++k) {
    Scalar lower[2], upper[2];
    for (int a = 0; a < 2; ++a) {
      lower[a] = wall.lower[a] + (wall.margin - in.insets(k, a));
      upper[a] = wall.upper[a] - (wall.margin + in.insets(k, 2 + a));
    }
    for (Eigen::Index r = 0; r < rows; ++r) {
      for (Eigen::Index c = 0; c < columns; ++c) {
        if (in.x(c) >= lower[0] && in.y(r) >= lower[1] && in.x(c) <= upper[0] && in.y(r) <= upper[1]) {
          cell_rows.push_back(r);
          cell_columns.push_back(c);
          cell_orientations.push_back(static_cast<std::int64_t>(k));
          out.valid(r, c) = true;
        }
      }
    }
    starts[k + 1] = static_cast<Eigen::Index>(cell_rows.size());
  }
  Eigen::Index const anchors = starts[orientations];

  // Unfilled floor cells under each scaled footprint, by summed-area table.
  std::vector<std::int64_t> unfilled(static_cast<std::size_t>(anchors), 0);
  std::int64_t max_unfilled = 1;
  if (floor) {
    IndexMatrix table = IndexMatrix::Zero(in.occupied.rows() + 1, in.occupied.cols() + 1);
    for (Eigen::Index r = 0; r < in.occupied.rows(); ++r) {
      for (Eigen::Index c = 0; c < in.occupied.cols(); ++c) {
        table(r + 1, c + 1) = table(r, c + 1) + table(r + 1, c) - table(r, c) + !in.occupied(r, c);
      }
    }
    std::int64_t peak = 0;
    for (Eigen::Index i = 0; i < anchors; ++i) {
      auto const k = cell_orientations[i];
      Scalar const x = in.x(cell_columns[i]), y = in.y(cell_rows[i]);
      auto const x0 = search_sorted(in.floor_x, x + in.footprints(k, 0), false);
      auto const x1 = search_sorted(in.floor_x, x + in.footprints(k, 2), true);
      auto const y0 = search_sorted(in.floor_y, y + in.footprints(k, 1), false);
      auto const y1 = search_sorted(in.floor_y, y + in.footprints(k, 3), true);
      unfilled[i] = table(y1, x1) - table(y0, x1) - table(y1, x0) + table(y0, x0);
      peak = std::max(peak, unfilled[i]);
    }
    max_unfilled = std::max<std::int64_t>(1, peak);
  }

  // Scored candidates: anchors whose kernel rests on finite heights.
  std::vector<Eigen::Index> anchor;
  std::vector<Scalar> height, support, placement, boundary, penalty;
  for (std::size_t k = 0; k < orientations; ++k) {
    Eigen::Index const begin = starts[k], count = starts[k + 1] - starts[k];
    if (count == 0) {
      continue;
    }
    Eigen::Map<IndexVector const> const r(cell_rows.data() + begin, count);
    Eigen::Map<IndexVector const> const c(cell_columns.data() + begin, count);
    cell_support_t const rest = kernel_support_at_cells(in.surface, in.kernels[k], in.contact_tolerance, r, c);
    std::size_t const first = anchor.size();
    for (Eigen::Index i = 0; i < count; ++i) {
      if (!std::isfinite(rest.support(i))) {
        continue;
      }
      if (!std::isfinite(rest.contact_height(i))) {
        throw std::logic_error("a resting kernel must have a finite contact height");
      }
      anchor.push_back(begin + i);
      height.push_back(rest.contact_height(i));
      support.push_back(rest.support(i));
      placement.push_back(rest.placement_height(i));
      // The wall narrows with the contact height; the stone stays inset.
      Scalar const z = clip(rest.contact_height(i) - wall.base_z, 0., wall.height);
      Scalar xy[2] = {in.x(c(i)), in.y(r(i))}, lower[2], upper[2];
      for (int a = 0; a < 2; ++a) {
        lower[a] = (wall.lower[a] + z * wall.lower_slope[a]) + (wall.margin - in.insets(k, a));
        upper[a] = (wall.upper[a] - z * wall.upper_slope[a]) - (wall.margin + in.insets(k, 2 + a));
      }
      boundary.push_back(boundary_proximity(xy, lower, upper));
      penalty.push_back(0.);
    }
    if (distance && anchor.size() > first) {
      RowMatrixX2 translations(static_cast<Eigen::Index>(anchor.size() - first), 2);
      for (std::size_t j = first; j < anchor.size(); ++j) {
        translations.row(static_cast<Eigen::Index>(j - first))
          << in.x(cell_columns[anchor[j]]), in.y(cell_rows[anchor[j]]);
      }
      VectorX const gaps = convex_polygon_distances(in.previous, in.polygons[k], translations);
      for (std::size_t j = first; j < anchor.size(); ++j) {
        Scalar const excess = nan_max(gaps(static_cast<Eigen::Index>(j - first)) - in.gap, 0.);
        penalty[j] = excess / (in.length + excess);
      }
    }
  }
  Eigen::Index const count = static_cast<Eigen::Index>(anchor.size());
  if (count == 0) {
    return out;
  }

  // Weighted terms, summed left to right as the Python expression is.
  Scalar h_min = height[0], h_max = height[0];
  for (Scalar h : height) {
    h_min = nan_min(h_min, h);
    h_max = nan_max(h_max, h);
  }
  Scalar h_span = python_max(h_max - h_min, 1e-6);
  if (in.normalization) {
    h_min = in.normalization->h_min;
    h_span = in.normalization->h_span;
    max_unfilled = in.normalization->max_unfilled;
  }
  auto const& w = in.weights;
  VectorX score(count), height_term(count), fill(count);
  std::vector<Eigen::Index> best(static_cast<std::size_t>(rows * columns), -1);
  for (Eigen::Index i = 0; i < count; ++i) {
    auto const a = anchor[i];
    height_term(i) = (height[i] - h_min) / h_span;
    fill(i) = static_cast<Scalar>(unfilled[a]) / static_cast<Scalar>(max_unfilled);
    score(i) = w.height * height_term(i) + w.support * support[i] + w.fill_area * fill(i)
      + w.target_boundary * boundary[i] + w.planar_bias * in.planar_bias(cell_rows[a], cell_columns[a])
      + w.distance * penalty[i];
    // Each cell keeps its highest score; NaN loses and ties keep the first.
    auto& winner = best[static_cast<std::size_t>(cell_rows[a] * columns + cell_columns[a])];
    if (winner < 0 || score(i) > score(winner) || (std::isnan(score(winner)) && !std::isnan(score(i)))) {
      winner = i;
    }
  }
  for (Eigen::Index cell = 0; cell < rows * columns; ++cell) {
    Eigen::Index const i = best[static_cast<std::size_t>(cell)];
    if (i < 0) {
      continue;
    }
    auto const a = anchor[i];
    Eigen::Index const r = cell_rows[a], c = cell_columns[a];
    out.scores(r, c) = score(i);
    out.candidate_mask(r, c) = true;
    out.height_term(r, c) = height_term(i);
    out.support(r, c) = support[i];
    out.fill_area(r, c) = fill(i);
    out.target_boundary(r, c) = boundary[i];
    out.planar_bias(r, c) = in.planar_bias(r, c);
    out.distance(r, c) = penalty[i];
    out.placement_height(r, c) = placement[i];
    out.orientation(r, c) = cell_orientations[a];
  }

  Scalar score_min = score(0), score_max = score(0);
  for (Eigen::Index i = 0; i < count; ++i) {
    score_min = nan_min(score_min, score(i));
    score_max = nan_max(score_max, score(i));
  }
  Scalar score_span = python_max(score_max - score_min, 1e-12);
  if (in.normalization) {
    score_min = in.normalization->score_min;
    score_span = in.normalization->score_span;
  }
  out.candidate_xy.resize(count, 2);
  out.candidate_score = score;
  out.candidate_height.resize(count);
  out.candidate_support.resize(count);
  out.candidate_placement.resize(count);
  out.candidate_boundary.resize(count);
  out.candidate_normalized.resize(count);
  out.candidate_orientation.resize(count);
  for (Eigen::Index i = 0; i < count; ++i) {
    auto const a = anchor[i];
    out.candidate_xy.row(i) << in.x(cell_columns[a]), in.y(cell_rows[a]);
    out.candidate_height(i) = height[i];
    out.candidate_support(i) = support[i];
    out.candidate_placement(i) = placement[i];
    out.candidate_boundary(i) = boundary[i];
    out.candidate_normalized(i) = clip((score(i) - score_min) / score_span, 0., 1.);
    out.candidate_orientation(i) = cell_orientations[a];
  }
  out.normalization = {h_min, h_span, max_unfilled, score_min, score_span};
  return out;
}

}  // namespace stacking_core::scoring
