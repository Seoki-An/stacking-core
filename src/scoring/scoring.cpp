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

}  // namespace stacking_core::scoring
