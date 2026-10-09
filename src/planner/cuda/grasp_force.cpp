#include "grasp_force.cuh"
#include "../../cuda/runtime.hpp"
#include "../grasp/force.hpp"

#include <stacking_core/planner/cuda_grasp_force.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace stacking_core {
  using namespace cuda_detail;

  namespace {

    Vector6 weight(grasp_force_config_t const& config) {
      Vector6 out = Vector6::Constant(config.weight.wrench);
      out.tail<3>() *= config.weight.moment;
      return out;
    }

    void validate(std::span<cuda_grasp_force_problem_t const> problems) {
      for (cuda_grasp_force_problem_t const& problem : problems) {
        std::size_t const count = problem.contacts.size();
        if (count > cuda_grasp_force_max_contacts) {
          throw std::invalid_argument(
            "CUDA grasp force problems hold at most 32 contacts");
        }
        if (
          !problem.warm_start.empty() &&
          problem.warm_start.size() != cuda_grasp_force_wrenches * count) {
          throw std::invalid_argument(
            "CUDA grasp force warm start needs one state per wrench and contact");
        }
      }
    }

    // One job per problem and wrench; state rows of a job follow its contacts.
    std::vector<grasp_force_job_t> make_jobs(
      std::span<cuda_grasp_force_problem_t const> problems,
      std::array<Vector6, 5> const& wrenches) {
      std::vector<grasp_force_job_t> jobs;
      jobs.reserve(cuda_grasp_force_wrenches * problems.size());
      int contact_offset = 0;
      int rows = 0;
      for (cuda_grasp_force_problem_t const& problem : problems) {
        int const count = static_cast<int>(problem.contacts.size());
        for (Vector6 const& wrench : wrenches) {
          grasp_force_job_t job;
          job.contact_offset = contact_offset;
          job.count = count;
          job.state_offset = rows;
          for (int c = 0; c < 6; ++c) {
            job.load[c] = pack_scalar(wrench[c]);
          }
          jobs.push_back(job);
          rows += count;
        }
        contact_offset += count;
      }
      return jobs;
    }

  }  // namespace

  namespace cuda_detail {
    grasp_force_params_t pack_grasp_force_params(grasp_force_config_t const& config) {
      contact_force_config_t const& admm = config.admm;
      if (config.solver != grasp_force_solver_e::cone_admm) {
        throw std::invalid_argument("CUDA grasp force solves only cone_admm");
      }
      if (
        !(config.rho > 0.0) || !(config.eps >= 0.0) ||
        !(config.friction > 0.0) || !(admm.beta_contact > 0.0) ||
        admm.max_iters <= 0 || admm.beta_update_interval <= 0) {
        throw std::invalid_argument("invalid CUDA grasp force configuration");
      }
      Vector6 const W = weight(config);
      grasp_force_params_t params {};
      for (int c = 0; c < 6; ++c) {
        params.weight[c] = pack_scalar(W[c]);
      }
      params.friction = pack_scalar(config.friction);
      params.eps = pack_scalar(config.eps);
      params.beta = pack_scalar(admm.beta_contact);
      params.beta_factor_max = pack_scalar(grasp_detail::admm_beta_factor_max);
      params.tol_abs = pack_scalar(admm.tol_abs);
      params.tol_rel = pack_scalar(admm.tol_rel);
      params.max_iters = admm.max_iters;
      params.interval = admm.beta_update_interval;
      return params;
    }
  }  // namespace cuda_detail

  class CudaGraspForceSolver::Impl {
  public:
    int device;
    cudaStream_t stream = nullptr;
    std::mutex mutex;
    struct storage_t {
      Buffer<grasp_force_job_t> jobs;
      Buffer<grasp_force_contact_t> contacts;
      Buffer<float> state;
    };
    std::unique_ptr<storage_t> storage;

    explicit Impl(int d) : device(d) {
      DeviceGuard guard(device);
      storage = std::make_unique<storage_t>();
      check(
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
        "grasp force stream");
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

  CudaGraspForceSolver::CudaGraspForceSolver(int device)
      : impl_(std::make_unique<Impl>(device)) {
  }

  CudaGraspForceSolver::~CudaGraspForceSolver() = default;

  std::vector<cuda_grasp_force_result_t> CudaGraspForceSolver::solve(
    std::span<cuda_grasp_force_problem_t const> problems,
    grasp_force_config_t const& config) {
    validate(problems);
    std::array<Vector6, 5> const wrenches =
      grasp_detail::disturbance_wrenches(config.wrench_scale);
    Vector6 const W = weight(config);
    std::vector<grasp_force_job_t> jobs = make_jobs(problems, wrenches);
    std::size_t const rows = jobs.empty()
      ? 0
      : static_cast<std::size_t>(jobs.back().state_offset + jobs.back().count);

    std::vector<float> state(8 * rows, 0.f);
    std::vector<grasp_force_contact_t> contacts;
    for (std::size_t p = 0, row = 0; p < problems.size(); ++p) {
      cuda_grasp_force_problem_t const& problem = problems[p];
      for (cuda_grasp_force_contact_t const& contact : problem.contacts) {
        Matrix36 const J = grasp_detail::contact_jacobian(
          contact.point, contact.normal, problem.center);
        grasp_force_contact_t packed;
        for (int r = 0; r < 3; ++r) {
          for (int c = 0; c < 6; ++c) {
            packed.jac[6 * r + c] = pack_scalar(J(r, c));
          }
        }
        packed.diag = pack_scalar(
          config.rho +
          config.weight.complementarity * contact.gap * contact.gap);
        contacts.push_back(packed);
      }
      for (cuda_grasp_force_state_t const& value : problem.warm_start) {
        std::copy(value.begin(), value.end(), state.begin() + 8 * row);
        ++row;
      }
      if (problem.warm_start.empty()) {
        row += cuda_grasp_force_wrenches * problem.contacts.size();
      }
    }

    grasp_force_params_t const params = pack_grasp_force_params(config);

    std::vector<grasp_force_job_t> solved;
    std::vector<float> rows_out;
    {
      std::lock_guard lock {impl_->mutex};
      DeviceGuard guard(impl_->device);
      Impl::storage_t& device = *impl_->storage;
      device.jobs.resize(jobs.size());
      device.contacts.resize(contacts.size());
      device.state.resize(state.size());
      device.jobs.upload(std::span<grasp_force_job_t const> {jobs}, impl_->stream);
      device.contacts.upload(
        std::span<grasp_force_contact_t const> {contacts}, impl_->stream);
      device.state.upload(std::span<float const> {state}, impl_->stream);
      launch_grasp_force(
        device.jobs.get(), static_cast<int>(jobs.size()), device.contacts.get(),
        device.state.get(), params, impl_->stream);
      solved = device.jobs.download(impl_->stream);
      rows_out = device.state.download(impl_->stream);
    }

    std::vector<cuda_grasp_force_result_t> out(problems.size());
    std::size_t job_index = 0;
    for (std::size_t p = 0; p < problems.size(); ++p) {
      cuda_grasp_force_problem_t const& problem = problems[p];
      cuda_grasp_force_result_t& result = out[p];
      std::size_t const count = problem.contacts.size();
      result.converged = true;
      for (std::size_t w = 0; w < cuda_grasp_force_wrenches; ++w, ++job_index) {
        grasp_force_job_t const& job = solved[job_index];
        result.iters = std::max(result.iters, job.iters);
        result.converged = result.converged && job.converged != 0;
        Vector6 residual = wrenches[w];
        for (std::size_t i = 0; i < count; ++i) {
          float const* row =
            rows_out.data() + 8 * (static_cast<std::size_t>(job.state_offset) + i);
          cuda_grasp_force_state_t value;
          std::copy(row, row + 8, value.begin());
          result.state.push_back(value);
          Vector3 const F =
            grasp_detail::contact_frame(problem.contacts[i].normal) *
            Vector3 {row[0], row[1], row[3]};
          result.forces.push_back(F);
          residual.head<3>() += F;
          residual.tail<3>() += (problem.contacts[i].point - problem.center).cross(F);
          Scalar const gap = problem.contacts[i].gap;
          result.value += 0.5 *
            (config.rho + config.weight.complementarity * gap * gap) *
            F.squaredNorm();
        }
        result.value += 0.5 * residual.dot(W.cwiseProduct(residual));
      }
    }
    return out;
  }

}  // namespace stacking_core
