#pragma once
#include "storage.cuh"
#include <stacking_core/cuda/queries.hpp>
namespace stacking_core::cuda_detail {
struct scene_data_t {
  cuda_job_t* jobs;
  cuda_body_t const* bodies;
  model_view_t const* models;
  std::size_t batch, body_capacity, geometry_capacity;
};
void launch_queries(scene_data_t scene, cuda_query_t const* queries,
                    cuda_query_result_t* results, std::size_t count,
                    cuda_direction_config_t config, unsigned kinds,
                    cudaStream_t stream, unsigned const* active = nullptr,
                    cuda_direction_config_t const* configs = nullptr);
void launch_pairs(scene_data_t scene, cuda_pair_t* pairs, std::size_t pair_capacity,
                  float margin, std::uint32_t excluded_tags,
                  std::uint32_t candidate_tag, cudaStream_t stream);
} // namespace stacking_core::cuda_detail
