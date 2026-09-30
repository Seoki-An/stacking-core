#include "packing.hpp"
#include "queries.cuh"
#include "storage.cuh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <stacking_core/cuda/context.hpp>
#include <stacking_core/geometry/dsf_vert.hpp>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace stacking_core {
namespace {
void check(cudaError_t error, char const* operation) {
  if (error != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}
class DeviceGuard {
public:
  explicit DeviceGuard(int device) {
    check(cudaGetDevice(&previous_), "cudaGetDevice");
    check(cudaSetDevice(device), "cudaSetDevice");
  }
  ~DeviceGuard() {
    cudaSetDevice(previous_);
  }

private:
  int previous_ = 0;
};
template <typename T> class Buffer {
public:
  Buffer() = default;
  explicit Buffer(std::size_t count) : count_(count) {
    if (count)
      check(cudaMalloc(reinterpret_cast<void**>(&data_),
                       cuda_detail::checked_product(count, sizeof(T))),
            "cudaMalloc");
  }
  ~Buffer() {
    if (data_)
      cudaFree(data_);
  }
  Buffer(Buffer const&) = delete;
  Buffer& operator=(Buffer const&) = delete;
  T* get() const {
    return data_;
  }
  std::size_t count() const {
    return count_;
  }
  std::size_t bytes() const {
    return count_ * sizeof(T);
  }
  void upload(std::span<T const> values, cudaStream_t stream) {
    if (values.size() > count_)
      throw std::length_error("CUDA buffer upload overflow");
    if (!values.empty())
      check(cudaMemcpyAsync(data_, values.data(), values.size_bytes(),
                            cudaMemcpyHostToDevice, stream),
            "cudaMemcpyAsync upload");
  }
  std::vector<T> download(cudaStream_t stream, std::size_t count = SIZE_MAX) const {
    count = std::min(count, count_);
    std::vector<T> values(count);
    if (count)
      check(cudaMemcpyAsync(values.data(), data_, count * sizeof(T),
                            cudaMemcpyDeviceToHost, stream),
            "cudaMemcpyAsync download");
    check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    return values;
  }

private:
  T* data_ = nullptr;
  std::size_t count_ = 0;
};
class ModelEntry {
public:
  std::shared_ptr<BodyModel const> owner;
  cuda_packed_model_t packed;
  Buffer<cuda_model_t> model;
  Buffer<cuda_geometry_t> geometries;
  Buffer<float> x, y, z;
  ModelEntry(std::shared_ptr<BodyModel const> value, cudaStream_t stream)
      : owner(std::move(value)), packed(pack_cuda_model(*owner)), model(1),
        geometries(packed.geometries.size()), x(packed.node_x.size()),
        y(packed.node_y.size()), z(packed.node_z.size()) {
    model.upload({&packed.model, 1}, stream);
    geometries.upload(packed.geometries, stream);
    x.upload(packed.node_x, stream);
    y.upload(packed.node_y, stream);
    z.upload(packed.node_z, stream);
    check(cudaStreamSynchronize(stream), "CUDA model upload");
  }
  cuda_detail::model_view_t view() const {
    return {model.get(), geometries.get(), x.get(), y.get(), z.get()};
  }
};
cuda_device_info_t device_info(int index) {
  cudaDeviceProp p;
  check(cudaGetDeviceProperties(&p, index), "cudaGetDeviceProperties");
  return {index, p.major, p.minor, p.name, p.totalGlobalMem};
}
} // namespace
std::vector<cuda_device_info_t> cuda_devices() {
  int count = 0;
  auto error = cudaGetDeviceCount(&count);
  if (error == cudaErrorNoDevice)
    return {};
  check(error, "cudaGetDeviceCount");
  std::vector<cuda_device_info_t> result;
  for (int i = 0; i < count; ++i)
    result.push_back(device_info(i));
  return result;
}
class CudaContext::Impl {
public:
  cuda_device_info_t info;
  cudaStream_t stream = nullptr;
  mutable std::mutex mutex;
  std::vector<std::unique_ptr<ModelEntry>> models;
  std::unordered_map<BodyModel const*, std::size_t> model_indices;
  explicit Impl(int device) : info(device_info(device)) {
    DeviceGuard guard(device);
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
          "cudaStreamCreate");
  }
  ~Impl() {
    int previous = 0;
    cudaGetDevice(&previous);
    if (cudaSetDevice(info.index) == cudaSuccess) {
      cudaStreamSynchronize(stream);
      models.clear();
      cudaStreamDestroy(stream);
      cudaSetDevice(previous);
    }
  }
  std::size_t cache(std::shared_ptr<BodyModel const> const& model) {
    if (!model)
      throw std::invalid_argument("CUDA model must not be null");
    auto found = model_indices.find(model.get());
    if (found != model_indices.end())
      return found->second;
    auto entry = std::make_unique<ModelEntry>(model, stream);
    auto index = models.size();
    models.push_back(std::move(entry));
    try {
      model_indices.emplace(model.get(), index);
    } catch (...) {
      models.pop_back();
      throw;
    }
    return index;
  }
};
class CudaWorkspace::Impl {
public:
  std::shared_ptr<CudaContext::Impl> context;
  cuda_capacity_t capacity;
  std::vector<cuda_scene_item_t> sources;
  // Own allocations as a group so they are freed under the correct device guard.
  class Storage {
  public:
    Buffer<cuda_job_t> jobs;
    Buffer<cuda_body_t> bodies;
    Buffer<cuda_geometry_instance_t> geometries;
    Buffer<cuda_detail::model_view_t> models;
    Buffer<cuda_pair_t> pairs;
    Buffer<cuda_contact_t> contacts;
    Buffer<cuda_incidence_t> incidences;
    std::unique_ptr<Buffer<cuda_query_t>> queries;
    std::unique_ptr<Buffer<cuda_query_result_t>> results;
    std::size_t bytes = 0;
    explicit Storage(cuda_capacity_t c)
        : jobs(c.batch), bodies(cuda_detail::checked_product(c.batch, c.bodies)),
          geometries(cuda_detail::checked_product(c.batch, c.geometries)),
          models(cuda_detail::checked_product(c.batch, c.bodies)),
          pairs(cuda_detail::checked_product(c.batch, c.pairs)),
          contacts(cuda_detail::checked_product(c.batch, c.contacts)),
          incidences(cuda_detail::checked_product(c.batch, c.incidences)) {
      for (auto size :
           {jobs.bytes(), bodies.bytes(), geometries.bytes(), models.bytes(),
            pairs.bytes(), contacts.bytes(), incidences.bytes()}) {
        if (size > std::numeric_limits<std::size_t>::max() - bytes)
          throw std::overflow_error("CUDA allocation byte count overflow");
        bytes += size;
      }
    }
  };
  std::unique_ptr<Storage> storage;
  Impl(std::shared_ptr<CudaContext::Impl> ctx, cuda_capacity_t c)
      : context(std::move(ctx)), capacity(c) {
    cuda_detail::validate_capacity(c);
    // Validate every allocation size before allocating anything.
    for (auto pair : {std::pair{c.bodies, sizeof(cuda_body_t)},
                      {c.geometries, sizeof(cuda_geometry_instance_t)},
                      {c.bodies, sizeof(cuda_detail::model_view_t)},
                      {c.pairs, sizeof(cuda_pair_t)},
                      {c.contacts, sizeof(cuda_contact_t)},
                      {c.incidences, sizeof(cuda_incidence_t)}})
      (void)cuda_detail::checked_product(
          cuda_detail::checked_product(c.batch, pair.first), pair.second);
    std::lock_guard lock(context->mutex);
    DeviceGuard guard(context->info.index);
    storage = std::make_unique<Storage>(c);
  }
  ~Impl() {
    std::lock_guard lock(context->mutex);
    int previous = 0;
    cudaGetDevice(&previous);
    if (cudaSetDevice(context->info.index) == cudaSuccess) {
      cudaStreamSynchronize(context->stream);
      storage.reset();
      cudaSetDevice(previous);
    }
  }
};
CudaContext::CudaContext(int device) : impl_(std::make_shared<Impl>(device)) {}
CudaContext::~CudaContext() = default;
cuda_device_info_t CudaContext::device() const {
  return impl_->info;
}
std::size_t CudaContext::model_count() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->models.size();
}
std::size_t CudaContext::cache_model(std::shared_ptr<BodyModel const> model) {
  std::lock_guard lock(impl_->mutex);
  DeviceGuard guard(impl_->info.index);
  return impl_->cache(model);
}
cuda_packed_model_t CudaContext::download_model(std::size_t index) const {
  std::lock_guard lock(impl_->mutex);
  DeviceGuard guard(impl_->info.index);
  auto const& entry = *impl_->models.at(index);
  return {entry.model.download(impl_->stream).front(),
          entry.geometries.download(impl_->stream), entry.x.download(impl_->stream),
          entry.y.download(impl_->stream), entry.z.download(impl_->stream)};
}
std::unique_ptr<CudaWorkspace> CudaContext::create_workspace(cuda_capacity_t capacity) {
  return std::unique_ptr<CudaWorkspace>(new CudaWorkspace(impl_, capacity));
}
CudaWorkspace::CudaWorkspace(std::shared_ptr<CudaContext::Impl> ctx, cuda_capacity_t c)
    : impl_(std::make_unique<Impl>(std::move(ctx), c)) {
  (void)upload({});
}
CudaWorkspace::~CudaWorkspace() = default;
cuda_capacity_t CudaWorkspace::capacity() const noexcept {
  return impl_->capacity;
}
std::size_t CudaWorkspace::allocated_bytes() const {
  std::lock_guard lock(impl_->context->mutex);
  auto const& s = *impl_->storage;
  return s.bytes + (s.queries ? s.queries->bytes() + s.results->bytes() : 0);
}
std::vector<cuda_job_t>
CudaWorkspace::upload(std::span<cuda_scene_item_t const> items) {
  auto const c = impl_->capacity;
  if (items.size() > c.batch)
    throw std::length_error("CUDA batch capacity exceeded; split the batch");
  for (auto const& item : items)
    if (!item.body_tags.empty() && item.body_tags.size() != item.scene.bodyCount())
      throw std::invalid_argument("CUDA body tags must match SceneView order and size");
  // Own the exact source snapshots until this submission is replaced/destroyed.
  std::vector<cuda_scene_item_t> sources(items.begin(), items.end());
  std::lock_guard lock(impl_->context->mutex);
  DeviceGuard guard(impl_->context->info.index);
  auto& context = *impl_->context;
  auto& device = *impl_->storage;
  cuda_batch_snapshot_t host;
  host.jobs.resize(c.batch);
  host.bodies.resize(device.bodies.count());
  host.geometries.resize(device.geometries.count());
  std::vector<cuda_detail::model_view_t> models(device.models.count());
  std::unordered_map<std::size_t, std::uint32_t> local_models;
  for (std::size_t j = 0; j < items.size(); ++j) {
    auto const& item = items[j];
    auto& job = host.jobs[j];
    job.request_id = item.request_id;
    job.frame = item.scene.frame().value();
    job.status = cuda_status_e::ready;
    auto fail = [&](cuda_resource_e resource, std::uint64_t required, std::uint64_t cap,
                    cuda_status_e status = cuda_status_e::capacity_overflow) {
      job.status = status;
      job.resource = resource;
      job.required = required;
      job.capacity = cap;
    };
    if (item.scene.bodyCount() > c.bodies) {
      fail(cuda_resource_e::bodies, item.scene.bodyCount(), c.bodies);
      continue;
    }
    std::size_t geometry_count = 0;
    for (std::size_t b = 0; b < item.scene.bodyCount(); ++b) {
      auto const& model = item.scene.body(b).model();
      if (model.geometryCount() > c.geometries - geometry_count) {
        fail(cuda_resource_e::geometries, geometry_count + model.geometryCount(),
             c.geometries);
        break;
      }
      geometry_count += model.geometryCount();
      for (std::size_t g = 0; g < model.geometryCount(); ++g) {
        auto const& geometry = model.geometry(g);
        if (geometry.type() == geometry_type_e::dsf_vert) {
          auto nodes = static_cast<DsfVertGeometry const&>(geometry).nodes().cols();
          if (nodes > 64) {
            fail(cuda_resource_e::dsf_nodes, nodes, 64,
                 cuda_status_e::unsupported_input);
            break;
          }
        }
      }
      if (job.status != cuda_status_e::ready)
        break;
    }
    if (job.status != cuda_status_e::ready)
      continue;
    job.body_count = static_cast<std::uint32_t>(item.scene.bodyCount());
    job.geometry_count = static_cast<std::uint32_t>(geometry_count);
    std::uint32_t geometry_index = 0;
    for (std::uint32_t b = 0; b < job.body_count; ++b) {
      auto const& body = item.scene.body(b);
      auto cached = context.cache(body.modelPtr());
      auto [entry, inserted] = local_models.try_emplace(
          cached, static_cast<std::uint32_t>(local_models.size()));
      if (inserted)
        models[entry->second] = context.models[cached]->view();
      auto& packed = host.bodies[j * c.bodies + b];
      packed.entity = body.id().value();
      packed.active = 1;
      packed.model = entry->second;
      packed.mobility = static_cast<std::uint32_t>(body.mobility());
      packed.tags = item.body_tags.empty() ? 0 : item.body_tags[b];
      packed.frame_from_body = cuda_detail::pack_pose(body.frameFromBody());
      packed.geometry_offset = geometry_index;
      packed.geometry_count = static_cast<std::uint32_t>(body.model().geometryCount());
      for (int axis = 0; axis < 3; ++axis) {
        packed.linear[axis] = cuda_detail::pack_scalar(body.motion().linear[axis]);
        packed.angular[axis] = cuda_detail::pack_scalar(body.motion().angular[axis]);
      }
      for (std::uint32_t g = 0; g < packed.geometry_count; ++g)
        host.geometries[j * c.geometries + geometry_index++] = {1, b, g};
    }
  }
  device.jobs.upload(host.jobs, context.stream);
  device.bodies.upload(host.bodies, context.stream);
  device.geometries.upload(host.geometries, context.stream);
  device.models.upload(models, context.stream);
  cuda_detail::reset_storage({device.jobs.get(), device.pairs.get(),
                              device.contacts.get(), device.incidences.get(), c.batch,
                              c.pairs, c.contacts, c.incidences},
                             context.stream);
  check(cudaStreamSynchronize(context.stream), "CUDA batch upload");
  impl_->sources = std::move(sources);
  host.jobs.resize(items.size());
  return host.jobs;
}
cuda_batch_snapshot_t CudaWorkspace::download() const {
  std::lock_guard lock(impl_->context->mutex);
  DeviceGuard guard(impl_->context->info.index);
  auto& s = *impl_->storage;
  auto stream = impl_->context->stream;
  return {s.jobs.download(stream), s.bodies.download(stream),
          s.geometries.download(stream)};
}

std::vector<cuda_query_result_t>
CudaWorkspace::evaluate(std::span<cuda_query_t const> queries,
                        cuda_direction_config_t config) {
  if (config.max_iters <= 0 || !std::isfinite(config.dir_tol) || config.dir_tol <= 0 ||
      !std::isfinite(config.radius_init) || config.radius_init <= 0 ||
      !std::isfinite(config.subproblem_tol) || config.subproblem_tol <= 0 ||
      !std::isfinite(config.gain_lower) || !std::isfinite(config.gain_upper) ||
      config.gain_lower < 0 || config.gain_upper <= config.gain_lower ||
      !std::isfinite(config.radius_reduction) || config.radius_reduction <= 0 ||
      config.radius_reduction >= 1 || !std::isfinite(config.radius_expansion) ||
      config.radius_expansion <= 1)
    throw std::invalid_argument("invalid CUDA direction configuration");
  auto c = impl_->capacity;
  if (queries.size() > cuda_detail::checked_product(c.batch, c.pairs))
    throw std::length_error("CUDA query batch exceeds workspace pair capacity");
  std::vector<std::size_t> counts(c.batch);
  for (auto const& q : queries)
    if (q.job < c.batch && ++counts[q.job] > c.pairs)
      throw std::length_error("CUDA per-job query capacity exceeded");
  if (queries.empty())
    return {};
  std::lock_guard lock(impl_->context->mutex);
  DeviceGuard guard(impl_->context->info.index);
  auto& s = *impl_->storage;
  auto stream = impl_->context->stream;
  if (!s.queries || s.queries->count() < queries.size()) {
    auto input = std::make_unique<Buffer<cuda_query_t>>(queries.size());
    auto output = std::make_unique<Buffer<cuda_query_result_t>>(queries.size());
    s.queries = std::move(input);
    s.results = std::move(output);
  }
  unsigned kinds = 0;
  for (auto const& q : queries)
    kinds |= q.kind == cuda_query_kind_e::contact
                 ? 2u
                 : (q.kind == cuda_query_kind_e::hausdorff ? 4u : 1u);
  s.queries->upload(queries, stream);
  cuda_detail::launch_queries(
      {s.jobs.get(), s.bodies.get(), s.models.get(), c.batch, c.bodies, c.geometries},
      s.queries->get(), s.results->get(), queries.size(), config, kinds, stream);
  return s.results->download(stream, queries.size());
}
cuda_pair_batch_t CudaWorkspace::detect_pairs(double margin,
                                              std::uint32_t excluded_tags,
                                              std::uint32_t candidate_tag) {
  if (!std::isfinite(margin) || margin < 0)
    throw std::invalid_argument("CUDA pair margin must be finite and nonnegative");
  std::lock_guard lock(impl_->context->mutex);
  DeviceGuard guard(impl_->context->info.index);
  auto& s = *impl_->storage;
  auto c = impl_->capacity;
  auto stream = impl_->context->stream;
  float device_margin = cuda_detail::pack_scalar(margin);
  cuda_detail::launch_pairs(
      {s.jobs.get(), s.bodies.get(), s.models.get(), c.batch, c.bodies, c.geometries},
      s.pairs.get(), c.pairs, device_margin, excluded_tags, candidate_tag, stream);
  cuda_pair_batch_t out;
  out.jobs = s.jobs.download(stream);
  out.pairs.resize(c.batch);
  auto pairs = s.pairs.download(stream);
  for (std::size_t j = 0; j < c.batch; ++j)
    if (out.jobs[j].status == cuda_status_e::ready)
      out.pairs[j].assign(pairs.begin() + j * c.pairs,
                          pairs.begin() + j * c.pairs + out.jobs[j].pair_count);
  return out;
}
} // namespace stacking_core
