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
// Three compact queues per scene: support, contact, and Hausdorff.
// Entries are local indices into the original query/result storage.
struct query_queue_t {
  unsigned* indices;
  unsigned* counts;
  std::size_t capacity, contact_offset, hausdorff_offset;
};
void launch_queued_queries(scene_data_t scene, cuda_query_t const* queries,
                           cuda_query_result_t* results, query_queue_t queue,
                           cuda_direction_config_t config,
                           cuda_direction_config_t const* hausdorff_configs,
                           cudaStream_t stream);
void launch_queries(scene_data_t scene, cuda_query_t const* queries,
                    cuda_query_result_t* results, std::size_t count,
                    cuda_direction_config_t config, unsigned kinds,
                    cudaStream_t stream, unsigned const* active = nullptr,
                    cuda_direction_config_t const* configs = nullptr);
void launch_pairs(scene_data_t scene, cuda_pair_t* pairs, std::size_t pair_capacity,
                  float margin, std::uint32_t excluded_tags,
                  std::uint32_t candidate_tag, cudaStream_t stream);
} // namespace stacking_core::cuda_detail
