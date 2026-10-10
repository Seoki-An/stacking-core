#pragma once

#include <chrono>

namespace stacking_core::detail {

  // Adds the scope's elapsed time to a profile field, when one is given.
  class ProfileTimer {
  public:
    using clock_t = std::chrono::steady_clock;

    explicit ProfileTimer(double* seconds)
        : seconds_(seconds),
          start_(seconds == nullptr ? clock_t::time_point {} : clock_t::now()) {
    }

    ~ProfileTimer() {
      if (seconds_ != nullptr) {
        *seconds_ += std::chrono::duration<double>(clock_t::now() - start_).count();
      }
    }

    ProfileTimer(ProfileTimer const&) = delete;
    ProfileTimer& operator=(ProfileTimer const&) = delete;

  private:
    double* seconds_;
    clock_t::time_point start_;
  };

}  // namespace stacking_core::detail
