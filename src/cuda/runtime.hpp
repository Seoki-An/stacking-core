#pragma once
#include "packing.hpp"
#include <algorithm>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace stacking_core::cuda_detail {
inline void check(cudaError_t error, char const *operation) {
  if (error != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}
class DeviceGuard {
public:
  explicit DeviceGuard(int device) {
    check(cudaGetDevice(&previous_), "cudaGetDevice");
    check(cudaSetDevice(device), "cudaSetDevice");
  }
  ~DeviceGuard() { cudaSetDevice(previous_); }

private:
  int previous_ = 0;
};
template <typename T> class Buffer {
public:
  Buffer() = default;
  explicit Buffer(std::size_t count) { resize(count); }
  // Call only after prior accesses finish. Shrinking preserves the allocation,
  // while downloads and uploads still use the requested logical size.
  void resize(std::size_t count) {
    if (count > capacity_) {
      T *next = nullptr;
      check(cudaMalloc(reinterpret_cast<void **>(&next),
                       cuda_detail::checked_product(count, sizeof(T))),
            "cudaMalloc");
      if (data_)
        cudaFree(data_);
      data_ = next;
      capacity_ = count;
    }
    count_ = count;
  }
  ~Buffer() {
    if (data_)
      cudaFree(data_);
  }
  Buffer(Buffer const &) = delete;
  Buffer &operator=(Buffer const &) = delete;
  T *get() const { return data_; }
  std::size_t count() const { return count_; }
  std::size_t bytes() const { return count_ * sizeof(T); }
  void upload(std::span<T const> values, cudaStream_t stream) {
    if (values.size() > count_)
      throw std::length_error("CUDA buffer upload overflow");
    if (!values.empty())
      check(cudaMemcpyAsync(data_, values.data(), values.size_bytes(), cudaMemcpyHostToDevice,
                            stream),
            "cudaMemcpyAsync upload");
  }
  std::vector<T> download(cudaStream_t stream, std::size_t count = SIZE_MAX) const {
    count = std::min(count, count_);
    std::vector<T> values(count);
    if (count)
      check(
          cudaMemcpyAsync(values.data(), data_, count * sizeof(T), cudaMemcpyDeviceToHost, stream),
          "cudaMemcpyAsync download");
    check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    return values;
  }

private:
  T *data_ = nullptr;
  std::size_t count_ = 0, capacity_ = 0;
};
} // namespace stacking_core::cuda_detail
