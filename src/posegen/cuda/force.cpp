#include "force.cuh"
#include "../../cuda/runtime.hpp"
#include "../validation.hpp"
#include <cmath>
#include <mutex>
#include <numeric>
#include <stacking_core/posegen/cuda_force.hpp>

namespace stacking_core {
using namespace cuda_detail;
class CudaForceSolver::Impl {
public:
  int device;
  cuda_capacity_t capacity;
  cudaStream_t stream = nullptr;
  std::mutex mutex;
  struct Storage {
    Buffer<force_job_t> jobs;
    Buffer<force_body_t> bodies;
    Buffer<force_contact_block_t> contacts;
    Buffer<force_incidence_block_t> incidences;
    explicit Storage(cuda_capacity_t c)
        : jobs(c.batch), bodies(checked_product(c.batch, c.bodies)),
          contacts(force_blocks(checked_product(c.batch, c.contacts))),
          incidences(force_blocks(checked_product(c.batch, c.incidences))) {}
    std::size_t bytes() const {
      return jobs.bytes() + bodies.bytes() + contacts.bytes() + incidences.bytes();
    }
  };
  std::unique_ptr<Storage> storage;
  Impl(cuda_capacity_t c, int d) : device(d), capacity(c) {
    validate_capacity(c);
    // All indices and CUDA launch dimensions below fit signed integers.
    if (c.batch > 65535 || c.bodies > INT32_MAX / 3 || c.contacts > INT32_MAX ||
        c.incidences > INT32_MAX / 3)
      throw std::invalid_argument("CUDA force capacity exceeds indexing limits");
    DeviceGuard guard(device);
    storage = std::make_unique<Storage>(c);
    try {
      check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "force stream");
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
CudaForceSolver::CudaForceSolver(cuda_capacity_t c, int device)
    : impl_(std::make_unique<Impl>(c, device)) {}
CudaForceSolver::~CudaForceSolver() = default;
std::size_t CudaForceSolver::allocated_bytes() const { return impl_->storage->bytes(); }

std::vector<cuda_force_result_t>
CudaForceSolver::solve(std::span<cuda_force_problem_t const> problems) {
  auto const cap = impl_->capacity;
  if (problems.size() > cap.batch)
    throw std::length_error("CUDA force batch capacity exceeded");
  std::vector<cuda_force_result_t> results(problems.size());
  std::vector<force_job_t> jobs(cap.batch);
  std::vector<force_body_t> bodies(checked_product(cap.batch, cap.bodies));
  std::vector<force_contact_block_t> contact_data(force_blocks(checked_product(cap.batch, cap.contacts)));
  force_contacts_t contacts{contact_data.data()};
  std::vector<force_incidence_block_t> packed(force_blocks(checked_product(cap.batch, cap.incidences)));
  force_incidences_t incidences{packed.data()};
  int max_iters = 0;
  for (std::size_t j = 0; j < problems.size(); ++j) {
    auto const &p = problems[j];
    posegen_detail::validate_config(p.config);
    if (p.config.force_solver.method != posegen_force_solver_e::graph_admm)
      throw std::invalid_argument("CUDA force solver supports only graph_admm");
    if (p.candidate != UINT32_MAX && p.candidate >= p.nodes.size())
      throw std::invalid_argument("CUDA force candidate index out of range");
    if (!p.warm_start.empty() && p.warm_start.size() != p.contacts.size())
      throw std::invalid_argument("CUDA force warm start must match contact order");
    std::size_t count = 0;
    for (auto const &e : p.contacts) {
      if (e.first >= p.nodes.size() ||
          (e.second != UINT32_MAX && (e.second >= p.nodes.size() || e.second == e.first)))
        throw std::invalid_argument("CUDA force contact body index invalid");
      if (!(e.friction >= 0) || !std::isfinite(e.friction) || !std::isfinite(e.gap) ||
          !e.jac[0].allFinite() || (e.second != UINT32_MAX && !e.jac[1].allFinite()))
        throw std::invalid_argument("CUDA force contact must be finite with nonnegative friction");
      count += e.second == UINT32_MAX ? 1 : 2;
    }
    auto &out = results[j];
    out.solver.converged = false;
    out.job.request_id = p.request_id;
    out.job.status = cuda_status_e::ready;
    auto overflow = [&](std::size_t n, std::size_t c, cuda_resource_e resource) {
      if (n <= c)
        return false;
      out.job.status = cuda_status_e::capacity_overflow;
      out.job.resource = resource;
      out.job.required = n;
      out.job.capacity = c;
      return true;
    };
    if (overflow(p.nodes.size(), cap.bodies, cuda_resource_e::bodies) ||
        overflow(p.contacts.size(), cap.contacts, cuda_resource_e::contacts) ||
        overflow(count, cap.incidences, cuda_resource_e::incidences))
      continue;
    out.job.body_count = p.nodes.size();
    out.job.contact_count = p.contacts.size();
    out.job.incidence_count = count;
    auto &job = jobs[j];
    auto const &obj = p.config.objective;
    auto const &solver = p.config.force_solver;
    job.status = obj.k_wrench.cwiseAbs().maxCoeff() == 0 && obj.k_comp == 0 ? 1 : 0;
    job.bodies = p.nodes.size();
    job.contacts = p.contacts.size();
    job.beta_contact = pack_scalar(solver.beta_contact);
    job.beta_consensus = pack_scalar(solver.beta_consensus);
    if (!(job.beta_contact > 0 && job.beta_consensus > 0))
      throw std::invalid_argument("CUDA force betas underflow FP32");
    auto &cfg = job.config;
    cfg.max_iters = solver.max_iters;
    cfg.interval = solver.beta_update_interval;
    cfg.tol_abs = pack_scalar(solver.tol_abs);
    cfg.tol_rel = pack_scalar(solver.tol_rel);
    cfg.rho = pack_scalar(obj.rho);
    cfg.k_comp = pack_scalar(obj.k_comp);
    cfg.eps = pack_scalar(obj.eps_cone);
    cfg.gravity = pack_scalar(obj.gravity);
    if (!(cfg.eps > 0))
      throw std::invalid_argument("CUDA cone epsilon underflows FP32");
    for (int r = 0; r < 6; ++r)
      for (int c = 0; c < 6; ++c)
        cfg.wrench[6 * r + c] = pack_scalar(obj.k_wrench(r, c));
    max_iters = std::max(max_iters, job.status == 0 ? cfg.max_iters : 0);
    auto *b = bodies.data() + j * cap.bodies;
    auto e = contacts + j * cap.contacts;
    auto inc = incidences + j * cap.incidences;
    double mass_sum = 0;
    int mass_count = 0;
    for (auto const &node : p.nodes) {
      if (!std::isfinite(node.mass) || node.mass < 0 || (!node.boundary && node.mass == 0))
        throw std::invalid_argument("CUDA force mass must be positive (boundary may be zero)");
      if (node.mass > 0) {
        mass_sum += node.mass;
        ++mass_count;
      }
    }
    double scale = mass_count ? mass_sum / mass_count : 1;
    if (!std::isfinite(scale))
      throw std::invalid_argument("CUDA force mass scale overflow");
    for (auto const &edge : p.contacts) {
      ++b[edge.first].count;
      if (edge.second != UINT32_MAX)
        ++b[edge.second].count;
    }
    int offset = 0;
    for (std::size_t n = 0; n < p.nodes.size(); ++n) {
      b[n].offset = offset;
      offset += b[n].count;
      b[n].count = 0;
      b[n].boundary = p.nodes[n].boundary;
      b[n].candidate = n == p.candidate;
      b[n].mass = pack_scalar(p.nodes[n].mass / scale);
    }
    for (std::size_t c = 0; c < p.contacts.size(); ++c) {
      auto const &edge = p.contacts[c];
      e[c].friction = pack_scalar(edge.friction);
      cuda_force_state_t warm;
      if (!p.warm_start.empty())
        warm = p.warm_start[c];
      for (float x : warm.representative)
        (void)pack_scalar(x);
      for (int k = 0; k < 3; ++k)
        e[c].representative[k] = warm.representative[k];
      for (int side = 0; side < (edge.second == UINT32_MAX ? 1 : 2); ++side) {
        auto n = side ? edge.second : edge.first;
        int idx = b[n].offset + b[n].count++;
        (side ? e[c].second : e[c].first) = idx;
        auto a = inc[idx];
        a.body = n;
        a.pair = edge.second != UINT32_MAX;
        double gap = std::max(edge.gap - obj.eps_comp, 0.);
        // Only the candidate incidence carries complementarity regularization.
        a.gap_sq = n == p.candidate ? pack_scalar(gap * gap) : 0;
        a.base = pack_scalar((a.pair ? .5 : 1.) * obj.rho +
                             (n == p.candidate ? obj.k_comp * gap * gap : 0));
        for (int r = 0; r < 3; ++r)
          for (int k = 0; k < 6; ++k)
            a.jac[6 * r + k] = pack_scalar(edge.jac[side](r, k));
        for (int k = 0; k < 3; ++k) {
          a.force[k] = pack_scalar(warm.force[side][k]);
          a.consensus[k] = pack_scalar(warm.consensus_dual[side][k]);
        }
        for (int k = 0; k < 4; ++k) {
          a.auxiliary[k] = pack_scalar(warm.auxiliary[side][k]);
          a.contact_dual[k] = pack_scalar(warm.contact_dual[side][k]);
        }
        if (job.status == 1) {
          for (int k = 0; k < 3; ++k) a.force[k] = 0;
          for (int k = 0; k < 3; ++k) a.consensus[k] = 0;
          for (int k = 0; k < 4; ++k) a.auxiliary[k] = 0;
          for (int k = 0; k < 4; ++k) a.contact_dual[k] = 0;
          for (int k = 0; k < 3; ++k)
            e[c].representative[k] = 0;
        }
      }
    }
  }
  if (problems.empty())
    return results;
  std::lock_guard lock(impl_->mutex);
  DeviceGuard guard(impl_->device);
  auto &s = *impl_->storage;
  auto stream = impl_->stream;
  try {
    s.jobs.upload(jobs, stream);
    s.bodies.upload(bodies, stream);
    s.contacts.upload(contact_data, stream);
    s.incidences.upload(packed, stream);
    force_view_t view{s.jobs.get(),    s.bodies.get(), {s.contacts.get()}, {s.incidences.get()},
                      problems.size(), cap.bodies,     cap.contacts,     cap.incidences};
    for (int iter = 0; iter < max_iters; ++iter) {
      force_sweep(view, stream);
      check(cudaGetLastError(), "CUDA force sweep launch");
      if ((iter + 1) % 32 == 0 || iter + 1 == max_iters) {
        jobs = s.jobs.download(stream, problems.size());
        if (std::none_of(jobs.begin(), jobs.end(), [](auto const &j) { return j.status == 0; }))
          break;
      }
    }
    force_finish(view, stream);
    check(cudaGetLastError(), "CUDA force finish launch");
    jobs = s.jobs.download(stream, problems.size());
    bodies = s.bodies.download(stream);
    contact_data = s.contacts.download(stream);
    contacts = {contact_data.data()};
    packed = s.incidences.download(stream);
    incidences = {packed.data()};
    for (std::size_t j = 0; j < problems.size(); ++j) {
      auto &out = results[j];
      auto const &job = jobs[j];
      if (job.status == 4)
        continue;
      out.status = job.status == 1   ? cuda_force_status_e::converged
                   : job.status == 2 ? cuda_force_status_e::iteration_limit
                                     : cuda_force_status_e::numerical_failure;
      out.solver.iters = job.iters;
      out.solver.converged = job.status == 1;
      out.solver.primal_residual = job.primal;
      out.solver.dual_residual = job.dual;
      out.beta_contact = job.beta_contact;
      out.beta_consensus = job.beta_consensus;
      out.beta_updates = job.beta_updates;
      out.factorizations = job.factorizations;
      out.c_feq = job.c_feq;
      out.c_comp = job.c_comp;
      out.c_reg = job.c_reg;
      out.cone_violation = job.cone_violation;
      if (job.status == 3)
        continue;
      for (int n = 0; n < job.bodies; ++n) {
        std::array<float, 6> wrench;
        std::copy_n(bodies[j * cap.bodies + n].wrench, 6, wrench.begin());
        out.net_wrenches.push_back(wrench);
      }
      for (int c = 0; c < job.contacts; ++c) {
        force_contact_t e = contacts[j * cap.contacts + c];
        cuda_force_state_t state;
        std::copy_n(e.representative, 3, state.representative.begin());
        for (int side = 0; side < (e.second < 0 ? 1 : 2); ++side) {
          force_incidence_t a = incidences[j * cap.incidences + (side ? e.second : e.first)];
          std::copy_n(a.force, 3, state.force[side].begin());
          std::copy_n(a.consensus, 3, state.consensus_dual[side].begin());
          std::copy_n(a.auxiliary, 4, state.auxiliary[side].begin());
          std::copy_n(a.contact_dual, 4, state.contact_dual[side].begin());
        }
        out.state.push_back(state);
        out.contact_multipliers.push_back(e.multiplier);
      }
    }
    return results;
  } catch (...) {
    // Keep host transfer sources alive until any queued work is drained.
    cudaStreamSynchronize(stream);
    throw;
  }
}
} // namespace stacking_core
