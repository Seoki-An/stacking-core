#pragma once
#include <stacking_core/cuda.hpp>
#include <stacking_core/posegen/cuda_force.hpp>
#include <stacking_core/posegen/types.hpp>

namespace stacking_core {
struct posegen_batch_item_t {
  std::uint64_t request_id;
  posegen_problem_t problem;
  posegen_config_t config;
};
enum class cuda_posegen_role_e : std::uint32_t {
  ordinary = 0,
  candidate = 1,
  target = 2,
  boundary = 4,
};
// Prepares scene data and roles only. Does not run a solver or retain/upload
// configuration for a future solve. Future numerical kernels own that contract.
// Uses CPU posegen validation and explicitly rejects non-ADMM force methods.
[[nodiscard]] std::vector<cuda_job_t>
upload_posegen_batch(CudaWorkspace& workspace,
                     std::span<posegen_batch_item_t const> items);
} // namespace stacking_core
