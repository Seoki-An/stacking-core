#pragma once
#include <stacking_core/posegen/types.hpp>
namespace stacking_core::posegen_detail {
void validate_config(posegen_config_t const& config);
void validate_problem(posegen_problem_t const& problem);
} // namespace stacking_core::posegen_detail
