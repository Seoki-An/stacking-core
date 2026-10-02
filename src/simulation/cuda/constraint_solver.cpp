#include "../../cuda/runtime.hpp"
#include "../validation.hpp"
#include "constraint.cuh"
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <mutex>
#include <set>
#include <stacking_core/simulation/cuda_constraint_solver.hpp>

namespace stacking_core {
using namespace cuda_detail;
namespace {
float scalar(double x) {
  float value = static_cast<float>(x);
  if (!std::isfinite(x) || !std::isfinite(value))
    throw std::invalid_argument("CUDA simulation input is not finite FP32");
  return value;
}
float positive(double x) {
  auto value = scalar(x);
  if (!(value > 0))
    throw std::invalid_argument(
        "CUDA simulation positive value underflows FP32");
  return value;
}
constraint_config_t pack(simulation_solver_config_t const &c) {
  simulation_detail::validate_solver_config(c);
  return {scalar(c.tol_abs),
          scalar(c.tol_rel),
          positive(c.beta_min),
          positive(c.beta_max),
          scalar(c.stagnation_tol),
          scalar(c.stagnation_min_metric),
          scalar(c.stagnation_headroom),
          scalar(c.stagnation_max_metric),
          c.max_iters,
          c.beta_update_interval,
          c.stagnation_window};
}
} // namespace
class CudaConstraintSolver::Impl {
public:
  int device;
  cuda_capacity_t capacity;
  cudaStream_t stream = nullptr;
  std::mutex mutex;
  struct Storage {
    Buffer<constraint_job_t> jobs;
    Buffer<constraint_body_t> bodies;
    Buffer<constraint_contact_t> contacts;
    Buffer<int> adjacency;
    explicit Storage(cuda_capacity_t c)
        : jobs(c.batch), bodies(checked_product(c.batch, c.bodies)),
          contacts(checked_product(c.batch, c.contacts)),
          adjacency(checked_product(c.batch, c.incidences)) {}
    std::size_t bytes() const {
      return jobs.bytes() + bodies.bytes() + contacts.bytes() +
             adjacency.bytes();
    }
  };
  std::unique_ptr<Storage> storage;
  Impl(cuda_capacity_t c, int d) : device(d), capacity(c) {
    validate_capacity(c);
    if (c.batch > 65535 || c.bodies > INT32_MAX || c.contacts > INT32_MAX / 2 ||
        c.incidences > INT32_MAX)
      throw std::invalid_argument(
          "CUDA simulation capacity exceeds indexing limits");
    DeviceGuard guard(device);
    storage = std::make_unique<Storage>(c);
    try {
      check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            "simulation stream");
    } catch (...) {
      storage.reset();
      throw;
    }
  }
  ~Impl() {
    int previous = 0;
    cudaGetDevice(&previous);
    if (cudaSetDevice(device) == cudaSuccess) {
      cudaStreamSynchronize(stream);
      storage.reset();
      cudaStreamDestroy(stream);
      cudaSetDevice(previous);
    }
  }
};
CudaConstraintSolver::CudaConstraintSolver(cuda_capacity_t c, int device)
    : impl_(std::make_unique<Impl>(c, device)) {}
CudaConstraintSolver::~CudaConstraintSolver() = default;
std::size_t CudaConstraintSolver::allocated_bytes() const {
  return impl_->storage->bytes();
}
std::vector<cuda_constraint_result_t> CudaConstraintSolver::solve(
    std::span<cuda_constraint_problem_t const> problems) {
  auto cap = impl_->capacity;
  if (problems.size() > cap.batch)
    throw std::length_error("CUDA simulation batch capacity exceeded");
  if (problems.empty())
    return {};
  std::set<std::uint64_t> ids;
  std::vector<cuda_constraint_result_t> results(problems.size());
  std::vector<constraint_job_t> jobs(problems.size());
  std::vector<constraint_body_t> bodies(
      checked_product(problems.size(), cap.bodies));
  std::vector<constraint_contact_t> contacts(
      checked_product(problems.size(), cap.contacts));
  std::vector<int> adjacency(checked_product(problems.size(), cap.incidences));
  for (std::size_t j = 0; j < problems.size(); ++j) {
    auto const &p = problems[j];
    auto &out = results[j];
    auto &job = jobs[j];
    if (!ids.insert(p.request_id).second)
      throw std::invalid_argument("duplicate CUDA simulation request ID");
    out.job.request_id = p.request_id;
    job.config = pack(p.config);
    if (!std::isfinite(p.dynamics_scale) || p.dynamics_scale <= 0 ||
        !std::isfinite(p.warm_beta) || p.warm_beta < 0)
      throw std::invalid_argument("invalid CUDA simulation scale or warm beta");
    job.scale_reference =
        positive(p.config.constraint_scale_reference * p.dynamics_scale);
    if (!p.warm_start.empty() &&
        (p.warm_start.size() != p.contacts.size() || p.warm_beta <= 0))
      throw std::invalid_argument(
          "CUDA simulation warm state requires matching contacts and beta");
    job.warm_beta = p.warm_beta > 0 ? positive(p.warm_beta) : 0;
    job.beta =
        positive(std::clamp(p.warm_beta > 0 ? p.warm_beta : p.config.beta_init,
                            p.config.beta_min, p.config.beta_max));
    auto overflow = [&](cuda_resource_e resource, std::size_t count,
                        std::size_t limit) {
      if (count <= limit)
        return false;
      out.job.status = cuda_status_e::capacity_overflow;
      out.job.resource = resource;
      out.job.required = count;
      out.job.capacity = limit;
      out.solver.converged = false;
      return true;
    };
    if (overflow(cuda_resource_e::bodies, p.nodes.size(), cap.bodies) ||
        overflow(cuda_resource_e::contacts, p.contacts.size(), cap.contacts))
      continue;
    std::size_t incidences = 0;
    for (auto const &c : p.contacts)
      incidences += c.second == UINT32_MAX ? 1 : 2;
    if (overflow(cuda_resource_e::incidences, incidences, cap.incidences))
      continue;
    job.bodies = p.nodes.size();
    job.contacts = p.contacts.size();
    out.job.body_count = job.bodies;
    out.job.contact_count = job.contacts;
    out.job.incidence_count = incidences;
    auto *b = bodies.data() + j * cap.bodies;
    auto *c = contacts.data() + j * cap.contacts;
    auto *adj = adjacency.data() + j * cap.incidences;
    for (std::size_t n = 0; n < p.nodes.size(); ++n) {
      auto const &node = p.nodes[n];
      if (!node.mass.allFinite() ||
          !node.mass.isApprox(node.mass.transpose(), 1e-12) ||
          Eigen::LLT<Matrix6>(node.mass).info() != Eigen::Success)
        throw std::invalid_argument("CUDA simulation dynamics matrix must be "
                                    "symmetric positive definite");
      for (int r = 0; r < 6; ++r) {
        b[n].momentum[r] = scalar(node.momentum[r]);
        for (int k = 0; k < 6; ++k)
          b[n].mass[6 * r + k] = scalar(node.mass(r, k));
      }
    }
    for (std::size_t k = 0; k < p.contacts.size(); ++k) {
      auto const &input = p.contacts[k];
      auto &contact = c[k];
      if (input.first >= p.nodes.size() ||
          (input.second != UINT32_MAX &&
           (input.second >= p.nodes.size() || input.first == input.second)) ||
          input.friction < 0)
        throw std::invalid_argument("invalid CUDA simulation contact");
      contact.first = input.first;
      contact.second = input.second == UINT32_MAX ? -1 : int(input.second);
      contact.friction = scalar(input.friction);
      int sides = contact.second < 0 ? 1 : 2;
      for (int side = 0; side < sides; ++side) {
        ++b[side ? contact.second : contact.first].count;
        for (int r = 0; r < 3; ++r)
          for (int a = 0; a < 6; ++a)
            contact.jac[side][6 * r + a] = scalar(input.jac[side](r, a));
      }
      for (int r = 0; r < 3; ++r) {
        contact.error[r] = scalar(input.error[r]);
        double norm = 0;
        for (int side = 0; side < sides; ++side)
          norm += input.jac[side].row(r).squaredNorm();
        if (!(norm > 0) || !std::isfinite(norm))
          throw std::invalid_argument("degenerate CUDA contact row");
        if (!p.warm_start.empty()) {
          contact.impulse[r] = scalar(p.warm_start[k].impulse[r]);
          for (int side = 0; side < sides; ++side)
            contact.auxiliary[side][r] =
                scalar(p.warm_start[k].auxiliary[side][r]);
        }
      }
    }
    int offset = 0;
    for (std::size_t n = 0; n < p.nodes.size(); ++n) {
      b[n].offset = offset;
      offset += b[n].count;
      b[n].count = 0;
    }
    for (int k = 0; k < job.contacts; ++k)
      for (int side = 0; side < (c[k].second < 0 ? 1 : 2); ++side) {
        auto &node = b[side ? c[k].second : c[k].first];
        adj[node.offset + node.count++] = 2 * k + side;
      }
    out.job.status = cuda_status_e::ready;
    job.status = 0;
  }
  std::scoped_lock lock(impl_->mutex);
  DeviceGuard guard(impl_->device);
  auto &s = *impl_->storage;
  auto stream = impl_->stream;
  try {
    s.jobs.upload(jobs, stream);
    s.bodies.upload(bodies, stream);
    s.contacts.upload(contacts, stream);
    s.adjacency.upload(adjacency, stream);
    solve_constraints({s.jobs.get(), s.bodies.get(), s.contacts.get(),
                       s.adjacency.get(), problems.size(), cap.bodies,
                       cap.contacts, cap.incidences},
                      stream);
    check(cudaGetLastError(), "CUDA simulation constraint launch");
    jobs = s.jobs.download(stream, problems.size());
    bodies = s.bodies.download(stream, bodies.size());
    contacts = s.contacts.download(stream, contacts.size());
  } catch (...) {
    cudaStreamSynchronize(stream);
    throw;
  }
  for (std::size_t j = 0; j < problems.size(); ++j) {
    auto const &job = jobs[j];
    auto &out = results[j];
    if (job.status == 5)
      continue;
    out.status = job.status == 1   ? cuda_constraint_status_e::converged
                 : job.status == 2 ? cuda_constraint_status_e::iteration_limit
                 : job.status == 3
                     ? cuda_constraint_status_e::stagnated
                     : cuda_constraint_status_e::numerical_failure;
    out.solver = {job.iters, job.status == 1, job.primal, job.dual};
    out.beta = job.beta;
    out.beta_updates = job.beta_updates;
    if (job.status == 4)
      continue;
    for (int n = 0; n < job.bodies; ++n) {
      Vector6 velocity;
      for (int r = 0; r < 6; ++r)
        velocity[r] = bodies[j * cap.bodies + n].velocity[r];
      out.velocities.push_back(velocity);
    }
    for (int k = 0; k < job.contacts; ++k) {
      auto const &c = contacts[j * cap.contacts + k];
      cuda_constraint_state_t state;
      Vector3 impulse;
      for (int r = 0; r < 3; ++r) {
        state.impulse[r] = c.impulse[r];
        impulse[r] = c.scale * c.impulse[r];
        for (int side = 0; side < 2; ++side)
          state.auxiliary[side][r] = c.auxiliary[side][r];
      }
      out.state.push_back(state);
      out.impulses.push_back(impulse);
      out.row_scales.push_back(c.scale);
    }
  }
  return results;
}
} // namespace stacking_core
