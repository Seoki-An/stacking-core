#pragma once
#include <stacking_core/cuda/context.hpp>
namespace stacking_core::cuda_detail {
float pack_scalar(double value);
cuda_pose_t pack_pose(pose_t const& pose);
void validate_capacity(cuda_capacity_t const& capacity);
std::size_t checked_product(std::size_t first, std::size_t second);
} // namespace stacking_core::cuda_detail
