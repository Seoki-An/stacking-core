#pragma once
#include "queries.cuh"
#include <functional>
#include <stacking_core/cuda/context.hpp>

namespace stacking_core::cuda_detail {
// Internal device pipeline access. The callback runs under the workspace's
// context mutex and device guard; its work is synchronized before returning.
struct workspace_access_t {
  static void run(CudaWorkspace &workspace,
                  std::function<void(scene_data_t, cuda_body_t *,
                                     cudaStream_t)> const &callback);
};
} // namespace stacking_core::cuda_detail
