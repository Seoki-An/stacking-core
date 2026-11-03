#include "../../src/posegen/force_graph.hpp"
#include "../../src/posegen/objective.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <source_location>
#include <stacking_core/geometry/dsf_vert.hpp>
#include <stacking_core/posegen/cuda_force.hpp>
#include <stdexcept>
using namespace stacking_core;
using namespace stacking_core::posegen_detail;
void force_sweep_tests();
namespace {
void require(bool yes, std::source_location loc = std::source_location::current()) {
  if (!yes)
    throw std::runtime_error("force check line " + std::to_string(loc.line()));
}
void near(double a, double b, double tol = 3e-4,
          std::source_location loc = std::source_location::current()) {
  if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > tol * (1 + std::abs(b)))
    throw std::runtime_error("force mismatch line " + std::to_string(loc.line()) + ": " +
                             std::to_string(a) + " vs " + std::to_string(b));
}
Matrix36 jac(Vector3 lever, double sign = 1) {
  Matrix3 cross;
  cross << 0, -lever.z(), lever.y(), lever.z(), 0, -lever.x(), -lever.y(), lever.x(), 0;
  Matrix36 out;
  out.leftCols<3>() = sign * Matrix3::Identity();
  out.rightCols<3>() = -sign * cross;
  return out;
}
cuda_force_problem_t problem(int bodies = 3) {
  cuda_force_problem_t p;
  p.candidate = bodies - 1;
  p.config.objective.k_comp = 3;
  // Include symmetric off-diagonal wrench weights, not just diagonal W.
  Matrix6 w = Matrix6::Identity();
  w(0, 3) = .2;
  w(2, 5) = -.1;
  p.config.objective.k_wrench = w.transpose() * w;
  p.config.force_solver.max_iters = 1500;
  p.config.force_solver.tol_abs = 3e-4;
  p.config.force_solver.tol_rel = 3e-5;
  for (int n = 0; n < bodies; ++n) {
    p.nodes.push_back({1. + n * .3, false});
    cuda_force_contact_t e;
    e.first = n;
    e.jac[0] = jac(Vector3(.03 * n, -.01 * n, -.5));
    e.friction = .6;
    p.contacts.push_back(e);
    if (n) {
      e.first = n - 1;
      e.second = n;
      e.jac[0] = jac(Vector3(.05, -.02, .5), -1);
      e.jac[1] = jac(Vector3(-.02, .01, -.5));
      e.gap = .06;
      p.contacts.push_back(e);
    }
  }
  return p;
}
cuda_force_result_t reference(cuda_force_problem_t const &p) {
  EntityId candidate{p.candidate == UINT32_MAX ? UINT64_MAX : p.candidate};
  ForceGraph graph(p.config, candidate);
  for (std::size_t n = 0; n < p.nodes.size(); ++n)
    graph.add_node(EntityId{n}, p.nodes[n].mass, p.nodes[n].boundary);
  std::vector<cuda_force_state_t> states(p.contacts.size());
  // Keep contact->edge association independent of map iteration order.
  std::vector<std::function<void(cuda_force_result_t &)>> collect;
  for (std::size_t c = 0; c < p.contacts.size(); ++c) {
    auto const &x = p.contacts[c];
    auto add = [&]<force_factor_e factor>() {
      using E = force_graph::edge_t<factor>;
      typename E::entity_array_t ids;
      typename E::jac_array_t j;
      typename E::point_array_t points, normals;
      for (std::size_t i = 0; i < E::cardinality; ++i) {
        ids[i] = EntityId{i ? x.second : x.first};
        j[i] = x.jac[i];
        points[i].setZero();
        normals[i] = Vector3::UnitZ();
      }
      auto &e =
          graph.add_edge<factor>(ids, j, points, normals, x.gap, x.friction, Matrix3::Identity());
      if (!p.warm_start.empty()) {
        auto const &warm = p.warm_start[c];
        for (int k = 0; k < 3; ++k)
          e.representative_force[k] = warm.representative[k];
        for (std::size_t i = 0; i < E::cardinality; ++i) {
          auto &node = graph.nodes().at(ids[i]);
          auto idx = e.node_indices[i];
          for (int k = 0; k < 3; ++k) {
            node.force_storage[idx][k] = warm.force[i][k];
            node.consensus_dual_storage[idx][k] = warm.consensus_dual[i][k];
          }
          for (int k = 0; k < 4; ++k) {
            node.contact_dual_storage[idx][k] = warm.contact_dual[i][k];
            e.auxiliary[i][k] = warm.auxiliary[i][k];
          }
        }
      }
      collect.push_back([&, c](cuda_force_result_t &out) {
        auto &state = out.state[c];
        for (int k = 0; k < 3; ++k)
          state.representative[k] = e.representative_force[k];
        for (std::size_t i = 0; i < E::cardinality; ++i) {
          for (int k = 0; k < 3; ++k) {
            state.force[i][k] = (*e.force[i])[k];
            state.consensus_dual[i][k] = (*e.consensus_dual[i])[k];
          }
          for (int k = 0; k < 4; ++k) {
            state.auxiliary[i][k] = e.auxiliary[i][k];
            state.contact_dual[i][k] = (*e.contact_dual[i])[k];
          }
        }
        out.contact_multipliers[c] = e.contact_multiplier;
      });
    };
    if (x.second == UINT32_MAX)
      add.template operator()<force_factor_e::ground_contact>();
    else
      add.template operator()<force_factor_e::pair_contact>();
  }
  cuda_force_result_t out;
  out.solver = graph.solve();
  out.status =
      out.solver.converged ? cuda_force_status_e::converged : cuda_force_status_e::iteration_limit;
  auto const &stats = graph.admm_stats();
  out.beta_contact = stats.beta_contact;
  out.beta_consensus = stats.beta_consensus;
  out.beta_updates = stats.beta_updates;
  out.factorizations = stats.factorizations;
  out.state.resize(p.contacts.size());
  out.contact_multipliers.resize(p.contacts.size());
  for (auto const &collect_one : collect)
    collect_one(out);
  Vector6 gravity = Vector6::Zero();
  gravity[2] = -p.config.objective.gravity;
  for (auto const &[id, n] : graph.nodes()) {
    Vector6 wrench = n.mass * gravity;
    if (n.force) {
      wrench += n.jac.transpose() * *n.force;
      out.c_reg += .5 * p.config.objective.rho *
                   n.force->dot(n.reg_scale.asDiagonal() * *n.force);
      if (!n.boundary) {
        out.c_feq += .5 * wrench.dot(p.config.objective.k_wrench * wrench);
        if (id == candidate)
          out.c_comp +=
              .5 * p.config.objective.k_comp * n.force->dot(n.gap.asDiagonal() * *n.force);
      }
    }
    std::array<float, 6> w;
    for (int k = 0; k < 6; ++k)
      w[k] = wrench[k];
    out.net_wrenches.push_back(w);
  }
  for (std::size_t c = 0; c < p.contacts.size(); ++c) {
    auto const &f = out.state[c].representative;
    out.cone_violation =
        std::max(out.cone_violation,
                 float(std::sqrt(f[0] * f[0] + f[1] * f[1] +
                                 p.config.objective.eps_cone * p.config.objective.eps_cone) -
                       p.contacts[c].friction * f[2]));
  }
  return out;
}
void compare(cuda_force_result_t const &a, cuda_force_result_t const &b, bool trajectory = false,
             double state_tol = 3e-4) {
  require(a.status == b.status);
  near(a.c_feq, b.c_feq);
  near(a.c_comp, b.c_comp);
  near(a.c_reg, b.c_reg);
  near(a.cone_violation, b.cone_violation);
  near(a.solver.primal_residual, b.solver.primal_residual, 5e-4);
  near(a.solver.dual_residual, b.solver.dual_residual, 5e-4);
  if (trajectory) {
    require(a.solver.iters == b.solver.iters);
    near(a.beta_contact, b.beta_contact, 1e-3);
    near(a.beta_consensus, b.beta_consensus, 1e-3);
    require(a.beta_updates == b.beta_updates);
    require(a.factorizations == b.factorizations);
  }
  require(a.state.size() == b.state.size());
  for (std::size_t c = 0; c < a.state.size(); ++c) {
    for (int k = 0; k < 3; ++k)
      near(a.state[c].representative[k], b.state[c].representative[k], state_tol);
    near(a.contact_multipliers[c], b.contact_multipliers[c], 1e-3);
    for (int i = 0; i < 2; ++i) {
      for (int k = 0; k < 3; ++k) {
        near(a.state[c].force[i][k], b.state[c].force[i][k], state_tol);
        if (trajectory)
          near(a.state[c].consensus_dual[i][k], b.state[c].consensus_dual[i][k]);
      }
      for (int k = 0; k < 4; ++k) {
        near(a.state[c].auxiliary[i][k], b.state[c].auxiliary[i][k], state_tol);
        if (trajectory)
          near(a.state[c].contact_dual[i][k], b.state[c].contact_dual[i][k]);
      }
    }
  }
  for (std::size_t n = 0; n < a.net_wrenches.size(); ++n)
    for (int k = 0; k < 6; ++k)
      near(a.net_wrenches[n][k], b.net_wrenches[n][k]);
}
void check_physics(cuda_force_problem_t const &p, cuda_force_result_t const &result) {
  require(result.status == cuda_force_status_e::converged ||
          result.status == cuda_force_status_e::iteration_limit);
  double mass_sum = 0;
  int mass_count = 0;
  for (auto const &n : p.nodes)
    if (n.mass > 0) {
      mass_sum += n.mass;
      ++mass_count;
    }
  double scale = mass_count ? mass_sum / mass_count : 1;
  std::vector<Vector6> w(p.nodes.size(), Vector6::Zero());
  std::vector<bool> connected(p.nodes.size(), false);
  for (std::size_t n = 0; n < p.nodes.size(); ++n)
    w[n][2] = -p.config.objective.gravity * p.nodes[n].mass / scale;
  double reg = 0, comp = 0, feq = 0, violation = 0, max_mu = 0, force_scale = 1;
  for (std::size_t c = 0; c < p.contacts.size(); ++c) {
    auto const &e = p.contacts[c];
    auto const &state = result.state[c];
    Vector3 rep(state.representative[0], state.representative[1], state.representative[2]);
    double eps = p.config.objective.eps_cone;
    violation = std::max(violation,
                         std::sqrt(rep.head<2>().squaredNorm() + eps * eps) - e.friction * rep[2]);
    max_mu = std::max(max_mu, e.friction);
    force_scale = std::max(force_scale, rep.norm());
    for (int side = 0; side < (e.second == UINT32_MAX ? 1 : 2); ++side) {
      auto n = side ? e.second : e.first;
      Vector3 f(state.force[side][0], state.force[side][1], state.force[side][2]);
      connected[n] = true;
      w[n] += e.jac[side].transpose() * f;
      reg += .5 * p.config.objective.rho *
             (e.second == UINT32_MAX ? 1. : .5) * f.squaredNorm();
      if (n == p.candidate && !p.nodes[n].boundary) {
        double gap = std::max(e.gap - p.config.objective.eps_comp, 0.);
        comp += .5 * p.config.objective.k_comp * gap * gap * f.squaredNorm();
      }
      auto const &aux = state.auxiliary[side];
      require(
          std::sqrt(aux[0] * double(aux[0]) + aux[1] * double(aux[1]) + aux[2] * double(aux[2])) <=
          e.friction * aux[3] + 2e-5 * (1 + std::abs(aux[3])));
    }
  }
  for (std::size_t n = 0; n < p.nodes.size(); ++n) {
    if (connected[n] && !p.nodes[n].boundary)
      feq += .5 * w[n].dot(p.config.objective.k_wrench * w[n]);
    for (int k = 0; k < 6; ++k)
      near(result.net_wrenches[n][k], w[n][k], 5e-5);
  }
  near(result.c_feq, feq, 5e-5);
  near(result.c_comp, comp, 5e-5);
  near(result.c_reg, reg, 5e-5);
  near(result.cone_violation, violation, 5e-5);
  // Expanded-cone distance and representative/copy distance bound the physical
  // smoothed cone violation. Disabled force objectives intentionally skip cones.
  if (result.solver.iters)
    require(violation <= (1 + max_mu) * result.solver.primal_residual + 2e-5 * force_scale);
}

void regularization_tests() {
  CudaForceSolver solver(cuda_capacity_t::small(4));
  for (double rho : {.005, .1}) {
    for (bool pair : {false, true}) {
      auto p = problem(1);
      p.config.objective.rho = rho;
      p.config.objective.k_comp = 0;
      p.config.objective.k_wrench = Matrix6::Identity();
      p.config.force_solver.max_iters = 20000;
      p.config.force_solver.tol_abs = 1e-5;
      p.config.force_solver.tol_rel = 1e-6;
      auto &e = p.contacts[0];
      e.jac[0] = jac(Vector3::Zero());
      if (pair) {
        p.nodes.push_back({1, true});
        e.second = 1;
        e.jac[1] = -e.jac[0];
      }
      auto const result = solver.solve(std::span(&p, 1))[0];
      require(result.status == cuda_force_status_e::converged);
      double const exact = p.config.objective.gravity / (1 + rho);
      near(result.state[0].representative[2], exact, 1e-5);
      near(result.c_reg, .5 * rho * exact * exact, 2e-5);
      compare(result, reference(p));
      check_physics(p, result);
    }
  }
}

void tests() {
  regularization_tests();
  force_sweep_tests();
  auto cap = cuda_capacity_t::small(16);
  CudaForceSolver solver(cap);
  std::vector<cuda_force_problem_t> jobs;
  jobs.push_back(problem(1));
  jobs.push_back(problem(3));
  auto boundary = problem(4);
  boundary.nodes[0].boundary = true;
  boundary.nodes[0].mass = 0;
  jobs.push_back(boundary);
  auto isolated = problem(2);
  isolated.nodes.push_back({20, false});
  jobs.push_back(isolated);
  auto empty = problem(1);
  empty.contacts.clear();
  jobs.push_back(empty);
  auto zero = problem(2);
  zero.config.objective.k_wrench.setZero();
  zero.config.objective.k_comp = 0;
  jobs.push_back(zero);
  auto capped = problem(3);
  capped.config.force_solver.max_iters = 1;
  jobs.push_back(capped);
  auto mass = problem(3);
  mass.nodes[0].mass = .01;
  mass.nodes[2].mass = 100;
  jobs.push_back(mass);
  for (std::size_t i = 0; i < jobs.size(); ++i)
    jobs[i].request_id = 100 + i;
  auto result = solver.solve(jobs);
  for (std::size_t i = 0; i < jobs.size(); ++i) {
    std::cout << "case " << i << " iters " << result[i].solver.iters << "\n";
    require(result[i].job.request_id == jobs[i].request_id);
    compare(result[i], reference(jobs[i]));
    check_physics(jobs[i], result[i]);
  }
  auto bytes = solver.allocated_bytes();
  // Fixed iteration prefixes bracket beta updates; compare full primal/dual state.
  for (int steps : {1, 2, 19, 20, 21, 40, 41}) {
    auto p = problem(3);
    p.config.force_solver.max_iters = steps;
    auto r = solver.solve(std::span(&p, 1))[0];
    compare(r, reference(p), true);
  }
  // Reused slots must refresh the invariant linear term after input changes,
  // while penalty updates within a solve must preserve it.
  auto original = problem(3);
  original.config.force_solver.max_iters = 41;
  auto before = solver.solve(std::span(&original, 1))[0];
  auto modified = original;
  modified.config.objective.gravity = 3.2;
  modified.config.objective.k_wrench *= 1.7;
  modified.nodes[1].mass = 4.3;
  modified.nodes[0].boundary = true;
  modified.contacts[1].jac[0](0, 5) = .43;
  compare(solver.solve(std::span(&modified, 1))[0], reference(modified), true);
  auto restored = solver.solve(std::span(&original, 1))[0];
  compare(restored, before, true, 0);
  // Warm starts preserve unscaled duals, but restart configured betas like CPU.
  for (std::size_t i = 0; i < jobs.size(); ++i)
    jobs[i].warm_start = result[i].state;
  auto warm = solver.solve(jobs);
  for (std::size_t i = 0; i < jobs.size(); ++i) {
    compare(warm[i], reference(jobs[i]));
    check_physics(jobs[i], warm[i]);
  }
  std::reverse(jobs.begin(), jobs.end());
  auto reordered = solver.solve(jobs);
  for (std::size_t i = 0; i < jobs.size(); ++i) {
    auto single = solver.solve(std::span(&jobs[i], 1))[0];
    compare(reordered[i], single, true);
  }
  require(solver.allocated_bytes() == bytes);
  require(solver.solve({}).empty());
  // Non-aligned scene strides share tiles; both state buffers cross tile
  // boundaries and leave partial allocation tiles. Reordering must stay exact.
  auto tiled_cap = cap;
  tiled_cap.batch = 7;
  tiled_cap.bodies = 3;
  tiled_cap.contacts = 5;
  tiled_cap.incidences = 7;
  CudaForceSolver tiled(tiled_cap);
  std::vector<cuda_force_problem_t> tiled_jobs;
  for (int i = 0; i < 7; ++i) {
    auto p = problem(3);
    p.config.force_solver.max_iters = 41;
    p.config.objective.gravity += .1 * i;
    tiled_jobs.push_back(p);
  }
  for (int pass = 0; pass < 2; ++pass) {
    auto packed = tiled.solve(tiled_jobs);
    for (std::size_t i = 0; i < tiled_jobs.size(); ++i)
      compare(packed[i], solver.solve(std::span(&tiled_jobs[i], 1))[0], true, 0);
    std::reverse(tiled_jobs.begin(), tiled_jobs.end());
  }
  auto narrow = cap;
  narrow.batch = 3;
  narrow.bodies = 4;
  narrow.contacts = 4;
  narrow.incidences = 5;
  CudaForceSolver bounded(narrow);
  auto bad = problem(5), valid = problem(1), incidence = problem(2);
  // 3 contacts, 4 incidences: append another pair to overflow incidences only.
  incidence.contacts.push_back(incidence.contacts.back());
  auto r = bounded.solve(std::vector{bad, valid, incidence});
  require(r[0].job.resource == cuda_resource_e::bodies && r[0].state.empty());
  require(r[1].status == cuda_force_status_e::converged);
  require(r[2].job.resource == cuda_resource_e::incidences && r[2].state.empty());
  auto overflow = problem(3);
  r = bounded.solve(std::span(&overflow, 1));
  require(r[0].job.resource == cuda_resource_e::contacts);
  auto malformed = problem(1);
  malformed.contacts[0].first = 99;
  bool threw = false;
  try {
    (void)solver.solve(std::span(&malformed, 1));
  } catch (std::invalid_argument const &) {
    threw = true;
  }
  require(threw);
  compare(solver.solve(std::span(&valid, 1))[0], reference(valid));
  auto changed = jobs.back();
  changed.warm_start.clear();
  changed.contacts[0].gap = .3;
  changed.config.objective.k_comp = 20;
  changed.contacts[0].jac[0](0, 3) = .5;
  compare(solver.solve(std::span(&changed, 1))[0], reference(changed));
  auto nonfinite = valid;
  nonfinite.contacts[0].jac[0].setConstant(1e30);
  auto failed = solver.solve(std::span(&nonfinite, 1))[0];
  require(failed.status == cuda_force_status_e::numerical_failure && failed.state.empty());
  auto invalid_warm = valid;
  invalid_warm.warm_start.resize(2);
  threw = false;
  try {
    (void)solver.solve(std::span(&invalid_warm, 1));
  } catch (std::invalid_argument const &) {
    threw = true;
  }
  require(threw);
  auto other = valid;
  other.config.force_solver.method = posegen_force_solver_e::interior_point;
  threw = false;
  try {
    (void)solver.solve(std::span(&other, 1));
  } catch (std::invalid_argument const &) {
    threw = true;
  }
  require(threw);
}
void workloads(char const *path) {
  std::ifstream input(path);
  unsigned model_count;
  input >> model_count;
  std::map<unsigned, std::shared_ptr<BodyModel const>> models;
  for (unsigned m = 0; m < model_count; ++m) {
    unsigned id, components;
    inertial_t inertial;
    input >> id >> inertial.mass >> components;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
        input >> inertial.inertia(r, c);
    std::vector<geometry_config_t> geometries;
    for (unsigned g = 0; g < components; ++g) {
      int count, sharpness;
      double epsilon, friction;
      input >> count >> sharpness >> epsilon >> friction;
      Matrix3X nodes(3, count);
      for (int n = 0; n < count; ++n)
        for (int k = 0; k < 3; ++k)
          input >> nodes(k, n);
      geometries.push_back(dsf_vert_geometry_config_t{
          .properties = {.id = GeometryId{g + 1}, .material = {.friction = friction}},
          .nodes = nodes,
          .sharpness = sharpness,
          .epsilon = epsilon});
    }
    models[id] = std::make_shared<BodyModel>(body_model_config_t{
        .id = BodyModelId{id}, .inertial = inertial, .geometries = std::move(geometries)});
  }
  unsigned count;
  input >> count;
  std::vector<cuda_force_problem_t> jobs;
  for (unsigned j = 0; j < count; ++j) {
    unsigned nb, candidate, nt, nf;
    input >> nb >> candidate >> nt >> nf;
    std::vector<EntityId> targets, boundaries, ids;
    for (unsigned n = 0; n < nt; ++n) {
      unsigned id;
      input >> id;
      targets.emplace_back(id);
    }
    for (unsigned n = 0; n < nf; ++n) {
      unsigned id;
      input >> id;
      boundaries.emplace_back(id);
    }
    std::vector<BodyInstance> bodies;
    for (unsigned n = 0; n < nb; ++n) {
      unsigned model, id;
      double p[7];
      input >> model >> id;
      for (double &x : p)
        input >> x;
      ids.emplace_back(id);
      bodies.emplace_back(body_instance_config_t{
          .id = ids.back(),
          .model = models.at(model),
          .frame_from_body = {Vector3(p[0], p[1], p[2]), Quaternion(p[6], p[3], p[4], p[5])}});
    }
    posegen_config_t cfg;
    auto &o = cfg.objective;
    auto &f = cfg.force_solver;
    input >> o.rho >> o.eps_comp >> o.eps_cone >> o.k_comp >> o.gravity >> o.ground_height >>
        o.narrow_phase_scene_tol >> o.narrow_phase_candidate_tol;
    for (int r = 0; r < 6; ++r)
      for (int c = 0; c < 6; ++c)
        input >> o.k_wrench(r, c);
    input >> f.max_iters >> f.beta_contact >> f.beta_consensus >> f.beta_update_interval >>
        f.tol_abs >> f.tol_rel;
    require(bool(input));
    auto scene = std::make_shared<SceneSnapshot>(
        scene_snapshot_config_t{.frame = FrameId{1}, .bodies = std::move(bodies)});
    posegen_problem_t problem{SceneView(scene, ids), EntityId{candidate}, targets, boundaries};
    // Build the exact CPU topology at the frozen input pose. Force weights do
    // not affect graph construction; disabling them avoids an extra solve here.
    auto capture_cfg = cfg;
    capture_cfg.objective.k_wrench.setZero();
    capture_cfg.objective.k_comp = 0;
    PoseObjective objective(capture_cfg, problem);
    (void)objective.eval(scene->body(EntityId{candidate}).frameFromBody());
    auto const &graph = objective.force_graph();
    cuda_force_problem_t p;
    p.request_id = j;
    p.config = cfg;
    std::map<EntityId, unsigned> indices;
    for (auto const &[id, node] : graph.nodes()) {
      indices[id] = p.nodes.size();
      if (id == problem.candidate)
        p.candidate = p.nodes.size();
      p.nodes.push_back({node.raw_mass, node.boundary});
    }
    auto add = [&]<force_factor_e factor>() {
      for (auto const &[entities, edge] : graph.edges<factor>()) {
        cuda_force_contact_t contact;
        contact.first = indices.at(entities[0]);
        contact.jac[0] = edge.jac[0];
        contact.gap = edge.gap;
        contact.friction = edge.friction;
        if constexpr (factor == force_factor_e::pair_contact) {
          contact.second = indices.at(entities[1]);
          contact.jac[1] = edge.jac[1];
        }
        p.contacts.push_back(contact);
      }
    };
    add.template operator()<force_factor_e::ground_contact>();
    add.template operator()<force_factor_e::pair_contact>();
    jobs.push_back(std::move(p));
  }
  auto cap = cuda_capacity_t::small(jobs.size());
  CudaForceSolver solver(cap);
  auto start = std::chrono::steady_clock::now();
  auto results = solver.solve(jobs);
  auto gpu_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  start = std::chrono::steady_clock::now();
  std::size_t contacts = 0, converged = 0, capped = 0, iteration_differences = 0;
  int max_iters = 0, max_iter_difference = 0;
  double max_force_error = 0;
  for (std::size_t j = 0; j < jobs.size(); ++j) {
    auto cpu = reference(jobs[j]);
    iteration_differences += results[j].solver.iters != cpu.solver.iters;
    max_iter_difference =
        std::max(max_iter_difference, std::abs(results[j].solver.iters - cpu.solver.iters));
    for (std::size_t c = 0; c < cpu.state.size(); ++c)
      for (int k = 0; k < 3; ++k)
        max_force_error =
            std::max(max_force_error, std::abs(double(results[j].state[c].representative[k]) -
                                               cpu.state[c].representative[k]) /
                                          (1 + std::abs(cpu.state[c].representative[k])));
    try {
      compare(results[j], cpu, false, 1e-3);
      check_physics(jobs[j], results[j]);
    } catch (std::exception const &e) {
      throw std::runtime_error("workload job " + std::to_string(j) + ": " + e.what());
    }
    contacts += jobs[j].contacts.size();
    converged += results[j].solver.converged;
    capped += results[j].status == cuda_force_status_e::iteration_limit;
    max_iters = std::max(max_iters, results[j].solver.iters);
  }
  auto reference_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  std::cout << "frozen jobs=" << jobs.size() << " contacts=" << contacts
            << " converged=" << converged << " capped=" << capped << " max_iters=" << max_iters
            << " device_bytes=" << solver.allocated_bytes()
            << " iteration_differences=" << iteration_differences
            << " max_iter_difference=" << max_iter_difference
            << " max_scaled_force_error=" << max_force_error
            << " gpu_upload_solve_download_ms=" << gpu_ms
            << " cpu_reference_with_checks_ms=" << reference_ms << '\n';
}

} // namespace
int main(int argc, char **argv) {
  try {
    if (cuda_devices().empty())
      return 77;
    if (argc > 1)
      workloads(argv[1]);
    else
      tests();
    std::cout << "CUDA force parity passed\n";
  } catch (std::exception const &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
