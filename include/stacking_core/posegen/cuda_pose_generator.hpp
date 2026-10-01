#pragma once
#include <optional>
#include <stacking_core/cuda/queries.hpp>
#include <stacking_core/posegen/cuda.hpp>
namespace stacking_core {
enum class cuda_posegen_status_e : std::uint32_t {
  converged,
  iteration_limit,
  geometry_failure,
  numerical_failure,
  capacity_overflow,
  unsupported_input,
  precision_limit
};
struct cuda_posegen_result_t {
  std::uint64_t request_id = 0;
  cuda_posegen_status_e status = cuda_posegen_status_e::unsupported_input;
  cuda_job_t job;
  int geometry_rejections = 0;
  std::optional<cuda_query_t> failed_query;
  std::optional<cuda_query_result_t> failed_feature;
  // Present only if a finite initial evaluation was obtained. On later failure,
  // this is the last accepted state, never a rejected trial or partial graph.
  std::optional<posegen_result_t> result;
  Scalar objective = 0;
  Vector6 gradient = Vector6::Zero();
  Matrix6 hessian = Matrix6::Zero();
};
// Experimental FP32 backend. Each call starts independent request histories;
// models/workspace are cached, while accepted and trial states stay on device.
// Inspect per-job status and inner solver convergence before using a result.
// Native workload and four-stage consumer parity are not yet release-qualified.
class CudaPoseGenerator {
public:
  explicit CudaPoseGenerator(cuda_capacity_t capacity, int device = 0);
  ~CudaPoseGenerator();
  CudaPoseGenerator(CudaPoseGenerator const &) = delete;
  CudaPoseGenerator &operator=(CudaPoseGenerator const &) = delete;
  [[nodiscard]] std::size_t allocated_bytes() const;
  [[nodiscard]] std::vector<cuda_posegen_result_t>
  solve(std::span<posegen_batch_item_t const> items);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace stacking_core
