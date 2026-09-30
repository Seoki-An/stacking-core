#include "math.cuh"
#include "queries.cuh"
#include <math_constants.h>
#include <stdexcept>

namespace stacking_core::cuda_detail {
namespace {
struct bounds_t {
  vec_t min, max;
  unsigned kind;
};
__device__ bounds_t bounds(cuda_bounds_t b, cuda_pose_t pose) {
  bounds_t out;
  out.kind = b.kind;
  if (b.kind != 1)
    return out;
  auto center =
      (vec(b.min[0], b.min[1], b.min[2]) + vec(b.max[0], b.max[1], b.max[2])) * .5f;
  auto extent =
      (vec(b.max[0], b.max[1], b.max[2]) - vec(b.min[0], b.min[1], b.min[2])) * .5f;
  auto R = rotation(normalized_pose(pose));
  auto c = position(pose) + R * center;
  for (float& v : R.v)
    v = fabsf(v);
  auto e = R * extent;
  auto abs_center = vec(fabsf(center(0)), fabsf(center(1)), fabsf(center(2)));
  auto magnitude = R * abs_center + e;
  // Outward rounding allowance for FP32 transforms: broad phase may keep extra
  // boundary pairs, but should not drop touching pairs due to quantization.
  for (int i = 0; i < 3; ++i) {
    float error =
        16 * FLT_EPSILON * (fabsf(c(i)) + fabsf(pose.value[i]) + magnitude(i));
    out.min(i) = nextafterf(c(i) - e(i) - error, -CUDART_INF_F);
    out.max(i) = nextafterf(c(i) + e(i) + error, CUDART_INF_F);
  }
  return out;
}
__device__ bool intersects(bounds_t a, bounds_t b, float margin) {
  if (!a.kind || !b.kind)
    return false;
  if (a.kind == 2 || b.kind == 2)
    return true;
  for (int i = 0; i < 3; ++i)
    if (a.min(i) > b.max(i) + margin || b.min(i) > a.max(i) + margin)
      return false;
  return true;
}
// One warp per scene. Ballot/prefix compaction preserves CPU body-pair then
// geometry-pair ordering, independent of scheduling between jobs.
__global__ void pairs_kernel(scene_data_t scene, cuda_pair_t* output, std::size_t cap,
                             float margin, unsigned excluded, unsigned candidate) {
  std::size_t job_index =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (job_index >= scene.batch)
    return;
  auto& job = scene.jobs[job_index];
  unsigned lane = threadIdx.x & 31;
  if (job.status != cuda_status_e::ready)
    return;
  if (lane == 0)
    job.pair_count = 0;
  auto const* bodies = scene.bodies + job_index * scene.body_capacity;
  // Do not silently omit unsupported geometry when a full collision set was requested.
  for (unsigned i = 0; i < job.body_count; ++i) {
    if (bodies[i].tags & excluded)
      continue;
    auto m = scene.models[bodies[i].model];
    for (unsigned g = 0; g < bodies[i].geometry_count; ++g)
      if (m.geometries[g].kind != cuda_geometry_e::dsf_vert) {
        if (lane == 0) {
          job.status = cuda_status_e::unsupported_input;
          job.resource = cuda_resource_e::geometries;
          job.pair_count = 0;
        }
        return;
      }
  }
  unsigned count = 0;
  for (unsigned i = 0; i < job.body_count; ++i)
    for (unsigned j = i + 1; j < job.body_count; ++j) {
      if ((bodies[i].tags | bodies[j].tags) & excluded)
        continue;
      bool ci = (bodies[i].tags & candidate) != 0,
           cj = (bodies[j].tags & candidate) != 0;
      if (candidate && ci == cj)
        continue;
      unsigned first = ci ? j : i, second = ci ? i : j;
      auto const& a = bodies[first];
      auto const& b = bodies[second];
      auto ma = scene.models[a.model], mb = scene.models[b.model];
      if (!intersects(bounds(ma.model->bounds, a.frame_from_body),
                      bounds(mb.model->bounds, b.frame_from_body), margin))
        continue;
      std::size_t total = static_cast<std::size_t>(a.geometry_count) * b.geometry_count;
      for (std::size_t base = 0; base < total; base += 32) {
        std::size_t index = base + lane;
        bool keep = false;
        unsigned ga = 0, gb = 0;
        if (index < total) {
          ga = index / b.geometry_count;
          gb = index % b.geometry_count;
          auto const& ag = ma.geometries[ga];
          auto const& bg = mb.geometries[gb];
          keep = intersects(
              bounds(ag.bounds, compose(a.frame_from_body, ag.body_from_geometry)),
              bounds(bg.bounds, compose(b.frame_from_body, bg.body_from_geometry)),
              margin);
        }
        unsigned mask = __ballot_sync(0xffffffffu, keep), size = __popc(mask);
        if (size > cap - count) {
          if (lane == 0) {
            job.status = cuda_status_e::capacity_overflow;
            job.resource = cuda_resource_e::pairs;
            job.required = static_cast<std::uint64_t>(count) + size;
            job.capacity = cap;
            job.pair_count = 0;
          }
          return;
        }
        if (keep) {
          unsigned rank = __popc(mask & ((1u << lane) - 1));
          output[job_index * cap + count + rank] = {a.geometry_offset + ga,
                                                    b.geometry_offset + gb};
        }
        count += size;
      }
    }
  if (lane == 0)
    job.pair_count = count;
}
} // namespace
void launch_pairs(scene_data_t scene, cuda_pair_t* pairs, std::size_t cap, float margin,
                  std::uint32_t excluded_tags, std::uint32_t candidate_tag,
                  cudaStream_t stream) {
  pairs_kernel<<<static_cast<unsigned>((scene.batch + 3) / 4), 128, 0, stream>>>(
      scene, pairs, cap, margin, excluded_tags, candidate_tag);
  auto error = cudaGetLastError();
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace stacking_core::cuda_detail
