#include <stacking_core/planner/cuda_motion_solver.hpp>

#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

namespace stacking_core {

  namespace {

    // A batch closes when no call has arrived for this long.
    constexpr std::chrono::microseconds batch_quiet {300};

    struct pending_t {
      motion_request_t request;
      std::optional<motion_result_t> result;
      std::exception_ptr error;
    };

  }  // namespace

  class CudaMotionBatcher::Impl {
  public:
    CudaMotionSolver solver;
    std::mutex mutex;
    std::condition_variable arrived;
    std::condition_variable solved;
    std::vector<pending_t*> queue;
    bool stop = false;
    std::thread dispatcher;

    explicit Impl(int device) : solver(device), dispatcher([this] { run(); }) {
    }

    ~Impl() {
      {
        std::lock_guard lock {mutex};
        stop = true;
      }
      arrived.notify_all();
      dispatcher.join();
    }

    void run() {
      std::unique_lock lock {mutex};
      while (true) {
        arrived.wait(lock, [&] { return stop || !queue.empty(); });
        if (stop) {
          return;
        }
        // Gather the calls that keep arriving.
        while (true) {
          std::size_t const size = queue.size();
          if (!arrived.wait_for(lock, batch_quiet, [&] { return stop || queue.size() > size; })) {
            break;
          }
          if (stop) {
            return;
          }
        }
        std::vector<pending_t*> batch;
        batch.swap(queue);
        lock.unlock();
        std::vector<motion_request_t> requests;
        requests.reserve(batch.size());
        for (pending_t* value : batch) {
          requests.push_back(std::move(value->request));
        }
        std::vector<motion_result_t> results;
        std::exception_ptr error;
        try {
          results = solver.solve(requests);
        } catch (...) {
          error = std::current_exception();
        }
        lock.lock();
        for (std::size_t i = 0; i < batch.size(); ++i) {
          if (error) {
            batch[i]->error = error;
          } else {
            batch[i]->result = std::move(results[i]);
          }
        }
        solved.notify_all();
      }
    }

    motion_result_t solve(motion_request_t request) {
      pending_t pending {.request = std::move(request), .result = std::nullopt, .error = nullptr};
      std::unique_lock lock {mutex};
      queue.push_back(&pending);
      arrived.notify_all();
      solved.wait(lock, [&] { return pending.result.has_value() || pending.error; });
      if (pending.error) {
        std::rethrow_exception(pending.error);
      }
      return std::move(*pending.result);
    }
  };

  CudaMotionBatcher::CudaMotionBatcher(int device) : impl_(std::make_unique<Impl>(device)) {
  }

  CudaMotionBatcher::~CudaMotionBatcher() = default;

  motion_result_t CudaMotionBatcher::solve(motion_request_t request) {
    return impl_->solve(std::move(request));
  }

  motion_solver_t make_cuda_motion_solver(int device) {
    auto batcher = std::make_shared<CudaMotionBatcher>(device);
    return [batcher](
             std::variant<free_motion_problem_t, grasped_motion_problem_t> const& problem,
             motion_planning_config_t const& config) {
      return batcher->solve(motion_request_t {.problem = problem, .config = config});
    };
  }

  motion_batch_solver_t make_cuda_motion_batch_solver(int device) {
    struct shared_t {
      explicit shared_t(int device) : solver(device) {
      }
      std::mutex mutex;
      CudaMotionSolver solver;
    };
    auto shared = std::make_shared<shared_t>(device);
    return [shared](std::vector<motion_request_t> const& requests) {
      std::lock_guard lock {shared->mutex};
      return shared->solver.solve(requests);
    };
  }

}  // namespace stacking_core
