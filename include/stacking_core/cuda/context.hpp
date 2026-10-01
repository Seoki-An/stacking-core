#pragma once

#include <stacking_core/cuda/packed.hpp>
#include <stacking_core/cuda/queries.hpp>
#include <stacking_core/scene/view.hpp>

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace stacking_core {
namespace cuda_detail { struct workspace_access_t; }

struct cuda_capacity_t {
  std::size_t batch = 1, bodies = 32, geometries = 128;
  std::size_t pairs = 4096, contacts = 512, incidences = 1024;
  [[nodiscard]] static cuda_capacity_t small(std::size_t batch = 1);
  [[nodiscard]] static cuda_capacity_t medium(std::size_t batch = 1);
};
struct cuda_device_info_t {
  int index = 0, major = 0, minor = 0;
  std::string name;
  std::size_t memory_bytes = 0;
};
// Throws on runtime/driver errors; an installed runtime with no devices returns
// an empty list. This distinguishes a broken runtime from an unavailable GPU.
[[nodiscard]] std::vector<cuda_device_info_t> cuda_devices();

struct cuda_packed_model_t {
  cuda_model_t model;
  std::vector<cuda_geometry_t> geometries;
  // Structure of arrays; each DSF occupies a zero-padded 32- or 64-node bucket.
  // Only node_count lanes contribute, even when padded values happen to be zero.
  std::vector<float> node_x, node_y, node_z;
};
[[nodiscard]] cuda_packed_model_t pack_cuda_model(BodyModel const& model);

struct cuda_scene_item_t {
  std::uint64_t request_id;
  SceneView scene;
  // Optional solver-defined tags, in SceneView order; empty means all zero.
  std::vector<std::uint32_t> body_tags;
};
struct cuda_batch_snapshot_t {
  // Full padded arrays, copied from device for inspection/testing.
  std::vector<cuda_job_t> jobs;
  std::vector<cuda_body_t> bodies;
  std::vector<cuda_geometry_instance_t> geometries;
};

struct cuda_pair_batch_t {
  std::vector<cuda_job_t> jobs;
  // Geometry-instance indices, relative to each job's padded geometry array.
  std::vector<std::vector<cuda_pair_t>> pairs;
};

class CudaWorkspace;
class CudaContext {
public:
  explicit CudaContext(int device = 0);
  ~CudaContext();
  CudaContext(CudaContext const&) = delete;
  CudaContext& operator=(CudaContext const&) = delete;

  [[nodiscard]] cuda_device_info_t device() const;
  [[nodiscard]] std::size_t model_count() const;
  // Cache identity is shared model object identity, never numeric model ID.
  [[nodiscard]] std::size_t cache_model(std::shared_ptr<BodyModel const> model);
  [[nodiscard]] cuda_packed_model_t download_model(std::size_t index) const;
  [[nodiscard]] std::unique_ptr<CudaWorkspace>
  create_workspace(cuda_capacity_t capacity);

private:
  class Impl;
  std::shared_ptr<Impl> impl_;
  friend class CudaWorkspace;
};

class CudaWorkspace {
public:
  ~CudaWorkspace();
  CudaWorkspace(CudaWorkspace const&) = delete;
  CudaWorkspace& operator=(CudaWorkspace const&) = delete;

  [[nodiscard]] cuda_capacity_t capacity() const noexcept;
  [[nodiscard]] std::size_t allocated_bytes() const;
  // Synchronous upload: resets all slots and counters, retains input snapshots,
  // and returns per-job packing status. A failed job is never partially active.
  // Batch overflow and malformed metadata throw before replacing the old batch.
  [[nodiscard]] std::vector<cuda_job_t>
  upload(std::span<cuda_scene_item_t const> items);
  [[nodiscard]] cuda_batch_snapshot_t download() const;
  // Warp-cooperative GPU queries. The query count per job may not exceed pairs
  // capacity; request/result buffers grow on demand and are reused thereafter.
  [[nodiscard]] std::vector<cuda_query_result_t> evaluate(
    std::span<cuda_query_t const> queries, cuda_direction_config_t config = {});
  // DSF-only broad/middle phase. Exclude bodies matching excluded_tags. If
  // candidate_tag is nonzero, keep candidate pairs only, with candidate second.
  // Results are ordered by SceneView body pair and local geometry indices.
  [[nodiscard]] cuda_pair_batch_t detect_pairs(
    double margin = 0, std::uint32_t excluded_tags = 0, std::uint32_t candidate_tag = 0);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
  CudaWorkspace(std::shared_ptr<CudaContext::Impl> context, cuda_capacity_t capacity);
  friend class CudaContext;
  friend struct cuda_detail::workspace_access_t;
};

} // namespace stacking_core
