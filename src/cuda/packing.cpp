#include "packing.hpp"
#include <cmath>
#include <limits>
#include <stacking_core/geometry/dsf_vert.hpp>
#include <stdexcept>

namespace stacking_core {
namespace cuda_detail {
std::size_t checked_product(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::overflow_error("CUDA workspace size overflow");
  return a * b;
}
void validate_capacity(cuda_capacity_t const& c) {
  if (checked_product(c.batch, c.bodies) >= std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument("CUDA batch model indices must fit 32 bits");
  for (auto n : {c.batch, c.bodies, c.geometries, c.pairs, c.contacts, c.incidences}) {
    if (!n || n >= std::numeric_limits<std::uint32_t>::max())
      throw std::invalid_argument(
          "CUDA capacities must be positive and fit a 32-bit index");
  }
}
float pack_scalar(double value) {
  if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
    throw std::invalid_argument("value exceeds CUDA FP32 range");
  return static_cast<float>(value);
}
cuda_pose_t pack_pose(pose_t const& p) {
  cuda_pose_t out;
  for (int i = 0; i < 3; ++i)
    out.value[i] = pack_scalar(p.position[i]);
  for (int i = 0; i < 4; ++i)
    out.value[i + 3] = pack_scalar(p.orientation.coeffs()[i]);
  return out;
}
} // namespace cuda_detail
namespace {
cuda_bounds_t pack_bounds(BoundingVolume const& b) {
  cuda_bounds_t result;
  result.kind = b.isUnbounded() ? 2 : b.is_finite() ? 1 : 0;
  if (b.is_finite())
    for (int i = 0; i < 3; ++i) {
      result.min[i] = std::nextafter(cuda_detail::pack_scalar(b.minimum()[i]),
                                     -std::numeric_limits<float>::infinity());
      result.max[i] = std::nextafter(cuda_detail::pack_scalar(b.maximum()[i]),
                                     std::numeric_limits<float>::infinity());
    }
  return result;
}
} // namespace
cuda_capacity_t cuda_capacity_t::small(std::size_t batch) {
  return {batch, 32, 128, 4096, 512, 1024};
}
cuda_capacity_t cuda_capacity_t::medium(std::size_t batch) {
  return {batch, 64, 256, 16384, 1024, 2048};
}
cuda_packed_model_t pack_cuda_model(BodyModel const& model) {
  cuda_packed_model_t result;
  result.model.id = model.id().value();
  result.model.bounds = pack_bounds(model.boundingVolume());
  if (model.hasInertial()) {
    auto const& inertial = model.inertial();
    result.model.has_inertial = 1;
    result.model.mass = cuda_detail::pack_scalar(inertial.mass);
    result.model.body_from_inertial =
        cuda_detail::pack_pose(inertial.body_from_inertial);
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
        result.model.inertia[r * 3 + c] =
            cuda_detail::pack_scalar(inertial.inertia(r, c));
  }
  if (model.geometryCount() >= std::numeric_limits<std::uint32_t>::max())
    throw std::length_error("CUDA model geometry index overflow");
  for (std::size_t i = 0; i < model.geometryCount(); ++i) {
    auto const& geometry = model.geometry(i);
    cuda_geometry_t g;
    g.id = geometry.id().value();
    g.body_from_geometry = cuda_detail::pack_pose(geometry.bodyFromGeometry());
    g.bounds = pack_bounds(geometry.boundingVolume());
    g.friction = cuda_detail::pack_scalar(geometry.material().friction);
    switch (geometry.type()) {
    case geometry_type_e::point:
      g.kind = cuda_geometry_e::point;
      break;
    case geometry_type_e::plane:
      g.kind = cuda_geometry_e::plane;
      break;
    case geometry_type_e::dsf_vert: {
      g.kind = cuda_geometry_e::dsf_vert;
      auto const& dsf = static_cast<DsfVertGeometry const&>(geometry);
      auto count = static_cast<std::size_t>(dsf.nodes().cols());
      if (count > 64)
        throw std::length_error(
            "CUDA DSF node capacity is 64; model was not truncated");
      g.node_count = static_cast<std::uint32_t>(count);
      g.node_stride = count <= 32 ? 32 : 64;
      if (result.node_x.size() >
          std::numeric_limits<std::uint32_t>::max() - g.node_stride)
        throw std::length_error("CUDA model node index overflow");
      g.node_offset = static_cast<std::uint32_t>(result.node_x.size());
      g.sharpness = dsf.sharpness();
      g.epsilon = static_cast<float>(dsf.epsilon());
      g.coefficient_threshold =
          static_cast<float>(std::pow(dsf.epsilon(), 1. / dsf.sharpness()));
      for (std::uint32_t n = 0; n < g.node_stride; ++n) {
        result.node_x.push_back(n < count ? cuda_detail::pack_scalar(dsf.nodes()(0, n))
                                          : 0.f);
        result.node_y.push_back(n < count ? cuda_detail::pack_scalar(dsf.nodes()(1, n))
                                          : 0.f);
        result.node_z.push_back(n < count ? cuda_detail::pack_scalar(dsf.nodes()(2, n))
                                          : 0.f);
      }
      break;
    }
    }
    result.geometries.push_back(g);
  }
  return result;
}
} // namespace stacking_core
