// Frozen 3D contact graphs only: excludes collision, integration and rollouts.
#include "../src/simulation/constraint_solver.hpp"
#include <algorithm>
#include <barrier>
#include <bit>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stacking_core/contact/friction.hpp>
#include <stacking_core/simulation/cuda_constraint_solver.hpp>
#include <string_view>
#include <thread>
using namespace stacking_core;
using namespace simulation_detail;
namespace {
struct fixture_t {
  cuda_constraint_problem_t problem;
  ConstraintSolver solver;
  std::map<EntityId, constraint_node_t> nodes;
};
fixture_t fixture(int id, int copies) {
  fixture_t f;
  auto &p = f.problem;
  p.request_id = id;
  p.config.stagnation_window = 0;
  int count = 4 << (id % 3);
  p.nodes.resize(count);
  for (int i = 0; i < count; ++i) {
    auto &node = p.nodes[i];
    node.mass = Matrix6::Identity();
    node.momentum[2] = -.04905 * (1 + .001 * id);
    f.nodes[EntityId{unsigned(i + 1)}] = {node.mass, node.momentum,
                                          Vector6::Zero()};
    cuda_constraint_contact_t c;
    c.first = i;
    c.friction = .6;
    c.jac[0].leftCols<3>() = Matrix3::Identity() * .005;
    if (i) {
      c.second = i - 1;
      c.jac[1] = -c.jac[0];
    }
    for (int copy = 0; copy < copies; ++copy) {
      p.contacts.push_back(c);
      constraint_factor_t factor;
      factor.id.first = EntityId{unsigned(i + 1)};
      factor.id.first_geometry = GeometryId{unsigned(copy + 1)};
      factor.entities = {EntityId{unsigned(i + 1)}};
      factor.jacobians = {c.jac[0]};
      if (i) {
        factor.entities.push_back(EntityId{unsigned(i)});
        factor.jacobians.push_back(c.jac[1]);
      }
      factor.error = Vector3::Zero();
      factor.hard_inequality = true;
      factor.projector = [](vector_x_t const &v) -> vector_x_t {
        return project_coulomb_impulse(v.head<3>(), .6);
      };
      f.solver.add_factor(std::move(factor));
    }
  }
  return f;
}
double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}
} // namespace
int main(int argc, char **argv) {
  int copies = 1;
  if (argc == 2 && std::string_view(argv[1]) == "--dense")
    copies = 8;
  else if (argc != 1) {
    std::cerr << "usage: cuda-simulation-benchmark [--dense]\n";
    return 1;
  }
  std::cout << std::setprecision(17);
  if (cuda_devices().empty())
    return 77;
  std::cout << "{\"scope\":\"cold frozen 3D SubADMM; excludes collision, "
               "integration and rollout\",\"contacts_per_link\":"
            << copies << ",\"cases\":[\n";
  bool comma = false;
  for (int batch : {32, 128, 512, 2048}) {
    std::vector<fixture_t> fixtures;
    std::vector<cuda_constraint_problem_t> problems;
    for (int i = 0; i < batch; ++i) {
      fixtures.push_back(fixture(i, copies));
      problems.push_back(fixtures.back().problem);
    }
    CudaConstraintSolver gpu(cuda_capacity_t::small(batch));
    std::vector<double> gt, ct, pt;
    std::vector<cuda_constraint_result_t> results;
    auto work = [&](int offset, int workers) {
      for (int i = offset; i < batch; i += workers) {
        auto &f = fixtures[i];
        (void)f.solver.solve(f.nodes, f.problem.config, 1);
      }
    };
    // Reuse CPU workers; thread creation/join is outside timed solves.
    std::barrier gate(13);
    std::vector<std::thread> threads;
    for (int worker = 0; worker < 12; ++worker)
      threads.emplace_back([&, worker] {
        for (int repeat = 0; repeat < 4; ++repeat) {
          gate.arrive_and_wait();
          work(worker, 12);
          gate.arrive_and_wait();
        }
      });
    auto cpu = [&](int workers) {
      for (auto &f : fixtures)
        f.solver.clear_warm_start();
      auto begin = std::chrono::steady_clock::now();
      if (workers == 1)
        work(0, 1);
      else {
        gate.arrive_and_wait();
        gate.arrive_and_wait();
      }
      return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                           begin)
          .count();
    };
    for (int repeat = 0; repeat < 4; ++repeat) {
      auto start = std::chrono::steady_clock::now();
      results = gpu.solve(problems);
      double g = std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - start)
                     .count();
      double c = cpu(1), p = cpu(12);
      if (repeat) {
        gt.push_back(g);
        ct.push_back(c);
        pt.push_back(p);
      }
    }
    for (auto &thread : threads)
      thread.join();
    // Hash explicit result values, never struct padding, for exact GPU parity.
    std::uint64_t hash = 14695981039346656037ull;
    auto record = [&](double value) {
      auto bits = std::bit_cast<std::uint64_t>(value);
      for (int b = 0; b < 8; ++b) {
        hash ^= (bits >> (8 * b)) & 255;
        hash *= 1099511628211ull;
      }
    };
    for (auto const &result : results) {
      record(static_cast<int>(result.status));
      record(result.solver.iters);
      record(result.solver.primal_residual);
      record(result.solver.dual_residual);
      record(result.beta);
      record(result.beta_updates);
      for (auto const &v : result.velocities)
        for (int r = 0; r < 6; ++r)
          record(v[r]);
      for (auto const &v : result.impulses)
        for (int r = 0; r < 3; ++r)
          record(v[r]);
      for (auto scale : result.row_scales)
        record(scale);
      for (auto const &state : result.state) {
        for (auto value : state.impulse)
          record(value);
        for (auto const &side : state.auxiliary)
          for (auto value : side)
            record(value);
      }
    }
    double error = 0;
    int converged = 0;
    int max_iters = 0;
    for (int i = 0; i < batch; ++i) {
      if (results[i].velocities.size() != fixtures[i].nodes.size())
        return 1;
      converged += results[i].solver.converged;
      max_iters = std::max(max_iters, results[i].solver.iters);
      for (std::size_t n = 0; n < results[i].velocities.size(); ++n)
        error = std::max(error, (results[i].velocities[n] -
                                 fixtures[i].nodes.at(EntityId{n + 1}).velocity)
                                    .cwiseAbs()
                                    .maxCoeff());
    }
    if (error > 3e-3)
      return 1;
    if (comma)
      std::cout << ",\n";
    comma = true;
    std::cout << "{\"batch\":" << batch << ",\"gpu_seconds\":" << median(gt)
              << ",\"cpu_serial_seconds\":" << median(ct)
              << ",\"cpu_12_workers_seconds\":" << median(pt)
              << ",\"max_velocity_error\":" << error
              << ",\"converged\":" << converged
              << ",\"max_iters\":" << max_iters << ",\"result_hash\":\"" << hash
              << "\"" << ",\"workspace_bytes\":" << gpu.allocated_bytes()
              << ",\"gpu_samples_seconds\":[" << gt[0] << "," << gt[1] << ","
              << gt[2] << "]}";
  }
  std::cout << "\n]}\n";
}
