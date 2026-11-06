#include "../../src/simulation/constraint_solver.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <source_location>
#include <stacking_core/contact/friction.hpp>
#include <stacking_core/simulation/cuda_constraint_solver.hpp>
#include <stdexcept>
using namespace stacking_core;
namespace {
void require(bool ok,
             std::source_location loc = std::source_location::current()) {
  if (!ok)
    throw std::runtime_error("CUDA simulation check line " +
                             std::to_string(loc.line()));
}
void near(double a, double b, double tol = 2e-5,
          std::source_location loc = std::source_location::current()) {
  if (!std::isfinite(a) || !std::isfinite(b) ||
      std::abs(a - b) > tol * (1 + std::abs(b)))
    throw std::runtime_error("CUDA simulation mismatch line " +
                             std::to_string(loc.line()) + ": " +
                             std::to_string(a) + " vs " + std::to_string(b));
}
cuda_constraint_problem_t single() {
  cuda_constraint_problem_t p;
  p.nodes.resize(1);
  p.nodes[0].momentum.head<3>() = Vector3(.1, 0, -.04905);
  p.contacts.resize(1);
  p.contacts[0].jac[0].leftCols<3>().setIdentity();
  p.contacts[0].friction = .6;
  p.config.constraint_scale_reference = 1;
  p.config.beta_min = p.config.beta_max = p.config.beta_init = 1;
  p.config.tol_abs = 1e-6;
  p.config.tol_rel = 1e-6;
  p.config.stagnation_window = 0;
  return p;
}
struct reference_t {
  simulation_detail::ConstraintSolver solver;
  std::map<EntityId, simulation_detail::constraint_node_t> nodes;
  std::vector<Vector3> impulses;
  explicit reference_t(cuda_constraint_problem_t const &p)
      : impulses(p.contacts.size(), Vector3::Zero()) {
    for (std::size_t i = 0; i < p.nodes.size(); ++i)
      nodes[EntityId{i + 1}] = {p.nodes[i].mass, p.nodes[i].momentum,
                                Vector6::Zero()};
    for (std::size_t k = 0; k < p.contacts.size(); ++k) {
      auto const &c = p.contacts[k];
      simulation_detail::constraint_factor_t f;
      f.id.first = EntityId{c.first + 1};
      f.id.first_geometry = GeometryId{k + 1};
      f.entities = {EntityId{c.first + 1}};
      f.jacobians = {c.jac[0]};
      if (c.second != UINT32_MAX) {
        f.entities.push_back(EntityId{c.second + 1});
        f.jacobians.push_back(c.jac[1]);
      }
      f.error = c.error;
      f.hard_inequality = true;
      f.projector = [&, k,
                     mu = c.friction](simulation_detail::vector_x_t const &v)
          -> simulation_detail::vector_x_t {
        impulses[k] = project_coulomb_impulse(v.head<3>(), mu);
        return impulses[k];
      };
      solver.add_factor(std::move(f));
    }
  }
  simulation_solver_stats_t solve(cuda_constraint_problem_t const &p) {
    return solver.solve(nodes, p.config, p.dynamics_scale);
  }
};
void check(cuda_constraint_problem_t const &p,
           cuda_constraint_result_t const &out, double tol = 3e-5) {
  require(out.velocities.size() == p.nodes.size());
  require(out.state.size() == p.contacts.size());
  std::vector<Vector6> residual(p.nodes.size()),
      projected(p.nodes.size(), Vector6::Zero());
  for (std::size_t n = 0; n < p.nodes.size(); ++n)
    residual[n] = p.nodes[n].mass * out.velocities[n] - p.nodes[n].momentum;
  for (std::size_t k = 0; k < p.contacts.size(); ++k) {
    auto const &c = p.contacts[k];
    Vector3 impulse = out.impulses[k];
    require(impulse.z() >= -tol);
    require(impulse.head<2>().norm() <= c.friction * impulse.z() + tol);
    for (int side = 0; side < (c.second == UINT32_MAX ? 1 : 2); ++side) {
      int n = side ? c.second : c.first;
      residual[n] -= c.jac[side].transpose() * impulse;
    }
  }
  double dual = 0;
  for (auto const &r : residual)
    dual = std::max(dual, r.cwiseAbs().maxCoeff());
  near(out.solver.dual_residual, dual, tol);
}
void parity(CudaConstraintSolver &gpu, cuda_constraint_problem_t p,
            double tol = 3e-5) {
  reference_t ref(p);
  auto stats = ref.solve(p);
  auto out = gpu.solve(std::span(&p, 1))[0];
  require(out.status != cuda_constraint_status_e::numerical_failure);
  if (out.solver.converged != stats.converged)
    std::cerr << "convergence mismatch: bodies=" << p.nodes.size()
              << " contacts=" << p.contacts.size()
              << " gpu=" << out.solver.iters << ":"
              << out.solver.primal_residual << "," << out.solver.dual_residual
              << " cpu=" << stats.iters << ":" << stats.primal_residual << ","
              << stats.dual_residual << '\n';
  require(out.solver.converged == stats.converged);
  for (std::size_t i = 0; i < p.nodes.size(); ++i)
    near((out.velocities[i] - ref.nodes.at(EntityId{i + 1}).velocity).norm(), 0,
         tol);
  check(p, out, tol);
}
void analytical(CudaConstraintSolver &gpu) {
  auto p = single();
  auto out = gpu.solve(std::span(&p, 1))[0];
  require(out.solver.converged);
  near(out.velocities[0][0], .1 - .6 * .04905);
  near(out.velocities[0][2], 0);
  check(p, out);
  parity(gpu, p);
  p.nodes[0].momentum[2] = 1;
  p.nodes[0].momentum[0] = 0;
  out = gpu.solve(std::span(&p, 1))[0];
  require(out.solver.converged);
  near(out.velocities[0][2], 1);
  near(out.impulses[0].norm(), 0);
  p.config.max_iters = 1;
  out = gpu.solve(std::span(&p, 1))[0];
  require(!out.solver.converged && out.solver.iters == 1);
  check(p, out);
  p = single();
  p.contacts[0].jac[0] *= .005;
  p.config = simulation_solver_config_t{};
  p.config.max_iters = 1;
  out = gpu.solve(std::span(&p, 1))[0];
  require(!out.solver.converged && out.solver.iters == 1);
  near(out.solver.primal_residual, 0);
  // Complete-sweep residuals, with a known preceding cold iterate.
  p = single();
  p.config.max_iters = 1;
  auto previous = gpu.solve(std::span(&p, 1))[0];
  p.config.max_iters = 2;
  out = gpu.solve(std::span(&p, 1))[0];
  float primal = 0;
  for (int r = 0; r < 3; ++r)
    primal = std::max(primal, std::abs(previous.state[0].impulse[r] -
                                       out.state[0].impulse[r]) /
                                  out.beta / out.row_scales[0]);
  near(out.solver.primal_residual, primal);
  check(p, out);
  p = single();
  p.config.tol_abs = 1e-9;
  p.config.tol_rel = 0;
  p.config.stagnation_window = 1;
  p.config.stagnation_tol = .99;
  p.config.stagnation_max_metric = 1e12;
  parity(gpu, p);
  out = gpu.solve(std::span(&p, 1))[0];
  require(out.status == cuda_constraint_status_e::stagnated &&
          !out.solver.converged);
  // Adaptive transition must agree at a hard three-sweep cap.
  p = single();
  p.nodes[0].momentum = Vector6::Zero();
  p.nodes[0].momentum[2] = -1;
  p.config.beta_init = .01;
  p.config.beta_min = 1e-4;
  p.config.beta_max = 1e4;
  p.config.beta_update_interval = 1;
  p.config.max_iters = 3;
  p.config.tol_abs = p.config.tol_rel = 0;
  parity(gpu, p);
  out = gpu.solve(std::span(&p, 1))[0];
  require(out.beta_updates > 0);
}
void warm_pair(CudaConstraintSolver &gpu) {
  auto p = single();
  p.nodes.resize(2);
  p.nodes[0].momentum = Vector6::Zero();
  p.nodes[0].momentum[2] = 1;
  p.nodes[1].mass *= 3;
  p.contacts[0].second = 1;
  p.contacts[0].jac[0] *= -1;
  p.contacts[0].jac[1] = -p.contacts[0].jac[0];
  p.config.constraint_scale_reference = 2;
  reference_t ref(p);
  ref.solve(p);
  auto out = gpu.solve(std::span(&p, 1))[0];
  require(out.solver.converged);
  near(out.velocities[0][2], .25);
  near(out.velocities[1][2], .25);
  near(out.impulses[0][2], .75);
  p.warm_start = out.state;
  p.warm_beta = out.beta;
  p.config.beta_min = p.config.beta_max = 10;
  p.config.max_iters = 1;
  ref.solve(p);
  out = gpu.solve(std::span(&p, 1))[0];
  near(out.velocities[0][2], .25);
  near(out.impulses[0][2], .75);
  check(p, out);
  near((out.velocities[0] - ref.nodes.at(EntityId{1}).velocity).norm(), 0);
}
cuda_constraint_problem_t chain(int count, bool heterogeneous) {
  auto p = single();
  p.nodes.resize(count);
  p.contacts.clear();
  p.config = simulation_solver_config_t{};
  p.config.stagnation_window = 0;
  for (int n = 0; n < count; ++n) {
    double mass = heterogeneous ? (n % 2 ? 10 : .1) : 1;
    p.nodes[n].mass = Matrix6::Identity() * mass;
    p.nodes[n].momentum = Vector6::Zero();
    p.nodes[n].momentum[2] = mass * (-.04905);
    cuda_constraint_contact_t c;
    c.first = n;
    c.jac[0].leftCols<3>() = Matrix3::Identity() * .005;
    if (n) {
      c.second = n - 1;
      c.jac[1] = -c.jac[0];
    }
    p.contacts.push_back(c);
  }
  return p;
}
void general(CudaConstraintSolver &gpu) {
  for (int n : {1, 2, 4, 8, 16}) {
    parity(gpu, chain(n, false), 3e-3);
    parity(gpu, chain(n, true), 3e-3);
  }
  auto p = single();
  Matrix6 a = Matrix6::Identity();
  a(0, 3) = .3;
  a(2, 4) = -.2;
  a(3, 5) = .1;
  p.nodes[0].mass = a.transpose() * a;
  p.contacts[0].jac[0].rightCols<3>() << 0, .2, -.1, -.2, 0, .3, .1, -.3, 0;
  p.contacts[0].error = Vector3(.003, 0, -.01);
  p.dynamics_scale = 2;
  parity(gpu, p);
  p.contacts.clear();
  parity(gpu, p); // Unconstrained momentum solve, zero sweeps.
  auto free = gpu.solve(std::span(&p, 1))[0];
  require(free.solver.iters == 0);
  p.nodes.clear();
  parity(gpu, p);
}
void batches(CudaConstraintSolver &gpu) {
  std::vector<cuda_constraint_problem_t> jobs;
  for (int i = 0; i < 129; ++i) {
    auto p = i % 3 ? single() : chain(4, false);
    p.request_id = 1000 + i;
    jobs.push_back(p);
  }
  auto out = gpu.solve(jobs);
  std::reverse(jobs.begin(), jobs.end());
  auto reversed = gpu.solve(jobs);
  for (std::size_t i = 0; i < jobs.size(); ++i) {
    auto const &a = out[out.size() - 1 - i];
    auto const &b = reversed[i];
    require(a.job.request_id == b.job.request_id && a.status == b.status &&
            a.solver.iters == b.solver.iters);
    require(a.velocities == b.velocities);
    require(a.impulses == b.impulses);
  }
  for (int i = 0; i < 3; ++i) {
    auto one = gpu.solve(std::span(&jobs[i], 1))[0];
    require(one.velocities == reversed[i].velocities);
  }
  // Many incidences on one body exercise more than a warp/block of contacts.
  auto dense = single();
  dense.contacts.resize(137, dense.contacts[0]);
  // This deliberately ill-conditioned graph can reach an FP32 residual floor
  // above 1e-6. Check the returned state and honest stopping status rather than
  // requiring FP64 and FP32 to declare convergence on the same threshold.
  reference_t dense_ref(dense);
  require(dense_ref.solve(dense).converged);
  auto dense_out = gpu.solve(std::span(&dense, 1))[0];
  near((dense_out.velocities[0] - dense_ref.nodes.at(EntityId{1}).velocity)
           .norm(),
       0, 3e-5);
  check(dense, dense_out, 1e-6);
  if (!dense_out.solver.converged) {
    require(dense_out.status == cuda_constraint_status_e::iteration_limit &&
            dense_out.solver.iters == dense.config.max_iters);
    require(dense_out.solver.dual_residual > dense.config.tol_abs);
  }
  // A positive double mass can become singular in FP32: fail this job only.
  auto tiny = single();
  tiny.request_id = 1;
  tiny.contacts.clear();
  tiny.nodes[0].mass *= 1e-46;
  std::vector<cuda_constraint_problem_t> numerical{single(), tiny};
  auto checked = gpu.solve(numerical);
  require(checked[0].solver.converged);
  require(checked[1].status == cuda_constraint_status_e::numerical_failure &&
          checked[1].velocities.empty() && checked[1].state.empty());
  require(gpu.solve({}).empty());
  auto cap = cuda_capacity_t::small(2);
  cap.contacts = 1;
  cap.bodies = 3;
  cap.incidences = 2;
  CudaConstraintSolver limited(cap);
  auto bad = chain(2, false);
  bad.request_id = 1;
  std::vector<cuda_constraint_problem_t> pair{single(), bad};
  auto result = limited.solve(pair);
  require(result[0].solver.converged &&
          result[1].job.resource == cuda_resource_e::contacts);
  require(result[1].velocities.empty() && !result[1].solver.converged);
  bad = single();
  bad.request_id = 1;
  bad.nodes.resize(4);
  pair[1] = bad;
  result = limited.solve(pair);
  require(result[1].job.resource == cuda_resource_e::bodies &&
          result[0].solver.converged);
  cap.contacts = 3;
  cap.incidences = 1;
  CudaConstraintSolver sparse(cap);
  pair[1] = chain(2, false);
  pair[1].request_id = 1;
  result = sparse.solve(pair);
  require(result[1].job.resource == cuda_resource_e::incidences &&
          result[0].solver.converged);
  // Nonfinite intermediate projection input must not be hidden by clamping
  // its normal component to zero.
  bad = single();
  bad.warm_beta = 1;
  bad.warm_start.resize(1);
  bad.warm_start[0].auxiliary[0] = {1e30f, 1e30f, 1e30f};
  bad.config.beta_min = bad.config.beta_max = 1e20;
  auto overflowed = gpu.solve(std::span(&bad, 1))[0];
  require(overflowed.status == cuda_constraint_status_e::numerical_failure &&
          overflowed.velocities.empty());
  bad = single();
  bad.contacts[0].jac[0].row(0).setZero();
  bool threw = false;
  try {
    (void)gpu.solve(std::span(&bad, 1));
  } catch (std::invalid_argument const &) {
    threw = true;
  }
  require(threw);
  parity(gpu, single());
}
// Reusing a workspace must not retain padding or strides from the prior batch.
void changing_shapes() {
  auto cap = cuda_capacity_t::small(3);
  cap.bodies = 16;
  cap.contacts = 65; // Deliberately not a multiple of the 32-contact tile.
  cap.incidences = 130;
  CudaConstraintSolver gpu(cap);
  // Cross the small-incidence register path and the grouped gather path.
  for (int count : {1, 3, 4, 5, 8, 33, 65, 31, 32, 1}) {
    auto dense = single();
    dense.request_id = 1;
    dense.contacts.resize(count, dense.contacts[0]);
    for (int k = 0; k < count; ++k) {
      auto &c = dense.contacts[k];
      c.friction = .3 + .01 * (k % 7);
      c.error = Vector3(.001 * (k % 3), -.001 * (k % 4), -.002);
      double arm = .01 * (k % 5 + 1);
      c.jac[0].rightCols<3>() << 0, arm, -arm, -arm, 0, arm, arm, -arm, 0;
    }
    dense.config.max_iters = 7;
    auto free = chain(count % 7 + 1, false);
    free.request_id = 2;
    free.contacts.clear();
    std::vector<cuda_constraint_problem_t> jobs{chain(4, false), dense, free};
    auto batch = gpu.solve(jobs);
    for (std::size_t i = 0; i < jobs.size(); ++i) {
      auto one = gpu.solve(std::span(&jobs[i], 1))[0];
      require(one.status == batch[i].status &&
              one.solver.iters == batch[i].solver.iters &&
              one.velocities == batch[i].velocities &&
              one.impulses == batch[i].impulses &&
              one.row_scales == batch[i].row_scales);
      require(one.beta == batch[i].beta &&
              one.solver.primal_residual == batch[i].solver.primal_residual &&
              one.solver.dual_residual == batch[i].solver.dual_residual);
      for (std::size_t k = 0; k < one.state.size(); ++k)
        require(one.state[k].impulse == batch[i].state[k].impulse &&
                one.state[k].auxiliary == batch[i].state[k].auxiliary);
      check(jobs[i], batch[i]);
    }
    parity(gpu, dense);
  }
}
} // namespace
int main() {
  if (cuda_devices().empty())
    return 77;
  try {
    CudaConstraintSolver gpu(cuda_capacity_t::small(129));
    analytical(gpu);
    warm_pair(gpu);
    general(gpu);
    batches(gpu);
    changing_shapes();
    std::cout << "CUDA 3D SubADMM checks passed; workspace bytes="
              << gpu.allocated_bytes() << '\n';
  } catch (std::exception const &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
