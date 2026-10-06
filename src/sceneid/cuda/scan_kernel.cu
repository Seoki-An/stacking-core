#include "scan_kernel.hpp"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace stacking_core::sceneid_detail {
namespace {

void check(cudaError_t error, char const* operation) {
  if (error != cudaSuccess) {
    throw std::runtime_error(
      std::string("sceneid CUDA ") + operation + ": " +
      cudaGetErrorString(error));
  }
}

template <typename T>
void allocate(T*& pointer, std::size_t count) {
  if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
    throw std::invalid_argument("sceneid CUDA buffer size overflow");
  }
  check(cudaMalloc(reinterpret_cast<void**>(&pointer), count * sizeof(T)),
        "allocation");
}

struct grid_sample_t {
  cuda_scan_point_t point;
  long long cell[3];
};

__device__ long long cell(double value, double width) {
  return static_cast<long long>(floor(value / width));
}

__device__ unsigned hash(long long x, long long y, long long z,
                         unsigned mask) {
  unsigned long long value =
    static_cast<unsigned long long>(x) * 0x9e3779b185ebca87ull ^
    static_cast<unsigned long long>(y) * 0xc2b2ae3d27d4eb4full ^
    static_cast<unsigned long long>(z) * 0x165667b19e3779f9ull;
  value ^= value >> 33;
  value *= 0xff51afd7ed558ccdull;
  return static_cast<unsigned>(value ^ (value >> 33)) & mask;
}

__device__ cuda_scan_point_t transform(
  cuda_scan_point_t point, cuda_scan_pose_t pose) {
  double const* q = pose.orientation;
  double const tx = 2.0 * (q[1] * point.z - q[2] * point.y);
  double const ty = 2.0 * (q[2] * point.x - q[0] * point.z);
  double const tz = 2.0 * (q[0] * point.y - q[1] * point.x);
  return {
    pose.position[0] + point.x + q[3] * tx + q[1] * tz - q[2] * ty,
    pose.position[1] + point.y + q[3] * ty + q[2] * tx - q[0] * tz,
    pose.position[2] + point.z + q[3] * tz + q[0] * ty - q[1] * tx,
  };
}

__global__ void build_grid(
  cuda_scan_sample_t const* samples, std::size_t count,
  cuda_scan_pose_t const* poses, grid_sample_t* transformed,
  int* heads, int* next, unsigned mask, double width) {
  std::size_t const index =
    static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  cuda_scan_sample_t const sample = samples[index];
  grid_sample_t item;
  item.point = transform(sample.body_point, poses[sample.stone_index]);
  item.cell[0] = cell(item.point.x, width);
  item.cell[1] = cell(item.point.y, width);
  item.cell[2] = cell(item.point.z, width);
  transformed[index] = item;
  unsigned const bucket = hash(item.cell[0], item.cell[1], item.cell[2], mask);
  next[index] = atomicExch(heads + bucket, static_cast<int>(index));
}

__global__ void nearest_kernel(
  cuda_scan_point_t const* points, std::size_t point_count,
  grid_sample_t const* samples, int const* heads, int const* next,
  unsigned mask, double width, cuda_nearest_t* nearest) {
  std::size_t const index =
    static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= point_count) return;
  cuda_scan_point_t const point = points[index];
  long long const cx = cell(point.x, width);
  long long const cy = cell(point.y, width);
  long long const cz = cell(point.z, width);
  std::size_t best = static_cast<std::size_t>(-1);
  double best_squared = width * width;
  for (int x = -1; x <= 1; ++x) {
    for (int y = -1; y <= 1; ++y) {
      for (int z = -1; z <= 1; ++z) {
        long long const nx = cx + x, ny = cy + y, nz = cz + z;
        unsigned const bucket = hash(nx, ny, nz, mask);
        for (int i = heads[bucket]; i >= 0; i = next[i]) {
          grid_sample_t const sample = samples[i];
          if (sample.cell[0] != nx || sample.cell[1] != ny ||
              sample.cell[2] != nz) continue;
          double const dx = point.x - sample.point.x;
          double const dy = point.y - sample.point.y;
          double const dz = point.z - sample.point.z;
          double const squared = dx * dx + dy * dy + dz * dz;
          if (squared < best_squared ||
              (squared == best_squared && static_cast<std::size_t>(i) < best)) {
            best_squared = squared;
            best = static_cast<std::size_t>(i);
          }
        }
      }
    }
  }
  nearest[index] = best == static_cast<std::size_t>(-1) ?
    cuda_nearest_t {best, CUDART_INF} :
    cuda_nearest_t {best, best_squared};
}

} // namespace

struct cuda_scan_workspace_t {
  cuda_scan_point_t* points = nullptr;
  cuda_scan_sample_t* samples = nullptr;
  cuda_scan_pose_t* poses = nullptr;
  grid_sample_t* transformed = nullptr;
  cuda_nearest_t* nearest = nullptr;
  int* heads = nullptr;
  int* next = nullptr;
  std::size_t point_count = 0, sample_count = 0, stone_count = 0;
  unsigned bucket_count = 0;
  double cutoff = 0.0;

  ~cuda_scan_workspace_t() {
    cudaFree(points);
    cudaFree(samples);
    cudaFree(poses);
    cudaFree(transformed);
    cudaFree(nearest);
    cudaFree(heads);
    cudaFree(next);
  }
};

cuda_scan_workspace_t* create_cuda_scan_workspace(
  std::vector<cuda_scan_point_t> const& points,
  std::vector<cuda_scan_sample_t> const& samples,
  double cutoff) {
  if (points.empty() || samples.empty() || !std::isfinite(cutoff) ||
      cutoff <= 0.0 || samples.size() > INT_MAX / 2) {
    throw std::invalid_argument("sceneid CUDA spatial scan inputs are invalid");
  }
  std::uint32_t max_stone = 0;
  for (auto const& sample : samples) {
    max_stone = std::max(max_stone, sample.stone_index);
  }
  auto result = std::make_unique<cuda_scan_workspace_t>();
  result->point_count = points.size();
  result->sample_count = samples.size();
  result->stone_count = static_cast<std::size_t>(max_stone) + 1;
  result->cutoff = cutoff;
  result->bucket_count = 1;
  while (result->bucket_count < 2 * samples.size()) {
    result->bucket_count *= 2;
  }
  allocate(result->points, points.size());
  allocate(result->samples, samples.size());
  allocate(result->poses, result->stone_count);
  allocate(result->transformed, samples.size());
  allocate(result->nearest, points.size());
  allocate(result->heads, result->bucket_count);
  allocate(result->next, samples.size());
  check(cudaMemcpy(result->points, points.data(),
                   points.size() * sizeof(cuda_scan_point_t),
                   cudaMemcpyHostToDevice), "point upload");
  check(cudaMemcpy(result->samples, samples.data(),
                   samples.size() * sizeof(cuda_scan_sample_t),
                   cudaMemcpyHostToDevice), "sample upload");
  return result.release();
}

void destroy_cuda_scan_workspace(cuda_scan_workspace_t* workspace) noexcept {
  delete workspace;
}

std::vector<cuda_nearest_t> cuda_nearest_samples(
  cuda_scan_workspace_t& workspace,
  std::vector<cuda_scan_pose_t> const& poses) {
  if (poses.size() != workspace.stone_count) {
    throw std::invalid_argument("sceneid CUDA pose count does not match samples");
  }
  constexpr std::size_t block_size = 128;
  std::size_t const point_blocks =
    (workspace.point_count + block_size - 1) / block_size;
  std::size_t const sample_blocks =
    (workspace.sample_count + block_size - 1) / block_size;
  if (point_blocks > static_cast<std::size_t>(INT_MAX) ||
      sample_blocks > static_cast<std::size_t>(INT_MAX)) {
    throw std::invalid_argument("sceneid CUDA scan exceeds launch limits");
  }
  check(cudaMemcpy(workspace.poses, poses.data(),
                   poses.size() * sizeof(cuda_scan_pose_t),
                   cudaMemcpyHostToDevice), "pose upload");
  check(cudaMemset(workspace.heads, 0xff,
                   workspace.bucket_count * sizeof(int)), "grid clear");
  build_grid<<<static_cast<unsigned>(sample_blocks), block_size>>>(
    workspace.samples, workspace.sample_count, workspace.poses,
    workspace.transformed, workspace.heads, workspace.next,
    workspace.bucket_count - 1, workspace.cutoff);
  check(cudaGetLastError(), "grid launch");
  nearest_kernel<<<static_cast<unsigned>(point_blocks), block_size>>>(
    workspace.points, workspace.point_count, workspace.transformed,
    workspace.heads, workspace.next, workspace.bucket_count - 1,
    workspace.cutoff, workspace.nearest);
  check(cudaGetLastError(), "nearest launch");
  std::vector<cuda_nearest_t> result(workspace.point_count);
  check(cudaMemcpy(result.data(), workspace.nearest,
                   result.size() * sizeof(cuda_nearest_t),
                   cudaMemcpyDeviceToHost), "result download");
  return result;
}

} // namespace stacking_core::sceneid_detail
