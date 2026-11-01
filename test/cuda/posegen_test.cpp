#include "../../src/posegen/objective.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <source_location>
#include <stacking_core/geometry/dsf_vert.hpp>
#include <stacking_core/geometry/plane.hpp>
#include <stacking_core/posegen/cuda_pose_generator.hpp>
#include <stacking_core/posegen/pose_generator.hpp>
#include <stdexcept>
using namespace stacking_core;
namespace {
void require(bool x,
             std::source_location loc = std::source_location::current()) {
  if (!x)
    throw std::runtime_error("posegen GPU check line " +
                             std::to_string(loc.line()));
}
void near(double a, double b, double tol = 5e-4,
          std::source_location loc = std::source_location::current()) {
  if (!std::isfinite(a) || !std::isfinite(b) ||
      std::abs(a - b) > tol * (1 + std::abs(b)))
    throw std::runtime_error("posegen GPU mismatch line " +
                             std::to_string(loc.line()) + ": " +
                             std::to_string(a) + " vs " + std::to_string(b));
}
std::shared_ptr<BodyModel const> model(double scale = 1,
                                       bool compound = false, double mass = 1.) {
  std::vector<geometry_config_t> geometries;
  for (int g = 0; g < (compound ? 2 : 1); ++g) {
    Matrix3X nodes(3, 8);
    int i = 0;
    for (double x : {-.4, .4})
      for (double y : {-.3, .3})
        for (double z : {-.35, .35})
          nodes.col(i++) = scale * Vector3(x + .25 * g, y, z + .08 * g);
    geometries.push_back(dsf_vert_geometry_config_t{
        .properties = {.id = GeometryId{unsigned(g + 1)},
                       .material = {.friction = .6}},
        .nodes = nodes,
        .sharpness = 20});
  }
  return std::make_shared<BodyModel>(
      body_model_config_t{.id = BodyModelId{1},
                          .inertial = inertial_t{.mass = mass},
                          .geometries = std::move(geometries)});
}
posegen_batch_item_t item(int type = 0) {
  auto m = model(1, type == 2);
  std::vector<BodyInstance> bodies;
  bodies.emplace_back(body_instance_config_t{
      .id = EntityId{10},
      .model = m,
      .frame_from_body = {
          Vector3(.04, -.03, type == 1 || type == 5 ? 1.02 : .55),
          Quaternion(Eigen::AngleAxisd(.15, Vector3(1, 2, 3).normalized()))}});
  std::vector<EntityId> ids{EntityId{10}}, targets, boundaries;
  if (type == 1 || type == 3 || type == 5) {
    bodies.emplace_back(body_instance_config_t{
        .id = EntityId{2},
        .model = m,
        .frame_from_body = {Vector3(0, 0, .35), Quaternion::Identity()}});
    ids.emplace_back(2);
    if (type == 3)
      boundaries.emplace_back(2);
  }
  if (type == 5) {
    // A placed body outside the candidate's contact component.
    bodies.emplace_back(body_instance_config_t{
        .id = EntityId{5},
        .model = m,
        .frame_from_body = {Vector3(3, 0, .35), Quaternion::Identity()}});
    ids.emplace_back(5);
  }
  if (type == 4) {
    bodies.emplace_back(body_instance_config_t{
        .id = EntityId{4},
        .model = model(1.5),
        .frame_from_body = {Vector3(1.1, .2, .6), Quaternion::Identity()}});
    ids.emplace_back(4);
    targets.emplace_back(4);
  }
  auto scene = std::make_shared<SceneSnapshot>(scene_snapshot_config_t{
      .frame = FrameId{3}, .bodies = std::move(bodies)});
  posegen_config_t cfg;
  cfg.objective.k_comp = 2;
  cfg.objective.k_gap_c = 40;
  cfg.objective.k_gap = .3;
  cfg.objective.k_box = .7;
  cfg.objective.w_box = .65;
  cfg.objective.k_reg = .2;
  cfg.objective.k_lower = .4;
  cfg.objective.k_target = 2;
  cfg.objective.narrow_phase_candidate_tol = .15;
  cfg.force_solver.tol_abs = 1e-3;
  cfg.force_solver.tol_rel = 1e-4;
  cfg.trust_region.tol = 1e6;
  return {unsigned(type),
          {SceneView(scene, ids), EntityId{10}, targets, boundaries},
          cfg};
}
void check_eval(posegen_batch_item_t const &item,
                cuda_posegen_result_t const &gpu) {
  require(gpu.result.has_value());
  posegen_detail::PoseObjective obj(item.config, item.problem);
  auto cpu =
      obj.eval(item.problem.scene.body(item.problem.candidate).frameFromBody());
  near(gpu.objective, cpu.objective);
  near(gpu.result->c_comp, cpu.c_comp);
  near(gpu.result->c_gap, cpu.c_gap);
  for (int k = 0; k < 6; ++k)
    near(gpu.gradient[k], cpu.grad[k], 2e-3);
  near((gpu.hessian - cpu.hess).norm() / std::max(1., cpu.hess.norm()), 0,
       3e-3);
  require(gpu.result->net_wrench.size() == cpu.net_wrench.size());
  for (auto const &[id, w] : cpu.net_wrench)
    for (int k = 0; k < 6; ++k)
      near(gpu.result->net_wrench.at(id)[k], w[k], 2e-3);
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
          .properties = {.id = GeometryId{g + 1},
                         .material = {.friction = friction}},
          .nodes = nodes,
          .sharpness = sharpness,
          .epsilon = epsilon});
    }
    models[id] = std::make_shared<BodyModel>(
        body_model_config_t{.id = BodyModelId{id},
                            .inertial = inertial,
                            .geometries = std::move(geometries)});
  }
  unsigned count;
  input >> count;
  std::vector<posegen_batch_item_t> jobs;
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
          .frame_from_body = {Vector3(p[0], p[1], p[2]),
                              Quaternion(p[6], p[3], p[4], p[5])}});
    }
    posegen_config_t cfg;
    auto &o = cfg.objective;
    auto &f = cfg.force_solver;
    input >> o.rho >> o.eps_comp >> o.eps_cone >> o.k_comp >> o.gravity >>
        o.ground_height >> o.narrow_phase_scene_tol >>
        o.narrow_phase_candidate_tol;
    for (int r = 0; r < 6; ++r)
      for (int c = 0; c < 6; ++c)
        input >> o.k_wrench(r, c);
    input >> f.max_iters >> f.beta_contact >> f.beta_consensus >>
        f.beta_update_interval >> f.tol_abs >> f.tol_rel;
    require(bool(input));
    auto scene = std::make_shared<SceneSnapshot>(scene_snapshot_config_t{
        .frame = FrameId{1}, .bodies = std::move(bodies)});
    posegen_problem_t problem{SceneView(scene, ids), EntityId{candidate},
                              targets, boundaries};
    input >> o.eps_gap >> o.eps_target >> o.k_gap >> o.k_gap_c >> o.k_target >>
        o.k_potential >> o.k_xy >> o.k_box >> o.k_reg >> o.k_lower >> o.w_box;
    input >> cfg.hausdorff.max_iters >> cfg.hausdorff.radius_init >>
        cfg.hausdorff.gain_ratio_lower_thresh >>
        cfg.hausdorff.gain_ratio_upper_thresh >>
        cfg.hausdorff.radius_reduction_rate >>
        cfg.hausdorff.radius_expansion_rate;
    cfg.trust_region.tol = 1e10;
    require(bool(input));
    jobs.push_back({j, problem, cfg});
  }
  CudaPoseGenerator gpu(cuda_capacity_t::small(jobs.size()));
  auto result = gpu.solve(jobs);
  std::cout << "{\"evaluations\":[";
  for (std::size_t j = 0; j < jobs.size(); ++j) {
    if (j)
      std::cout << ',';
    auto const &g = result[j];
    posegen_detail::PoseObjective obj(jobs[j].config, jobs[j].problem);
    auto cpu = obj.eval(
        jobs[j].problem.scene.body(jobs[j].problem.candidate).frameFromBody());
    auto cpu_contacts =
        obj.force_graph()
            .edges<posegen_detail::force_factor_e::ground_contact>()
            .size() +
        obj.force_graph()
            .edges<posegen_detail::force_factor_e::pair_contact>()
            .size();
    std::cout << "{\"index\":" << j << ",\"status\":" << int(g.status)
              << ",\"gpu_contacts\":" << g.job.contact_count
              << ",\"cpu_contacts\":" << cpu_contacts;
    if (g.result) {
      std::cout << ",\"value_error\":"
                << std::abs(g.objective - cpu.objective) /
                       (1 + std::abs(cpu.objective))
                << ",\"gradient_error\":"
                << (g.gradient - cpu.grad).norm() /
                       std::max(1., cpu.grad.norm())
                << ",\"hessian_error\":"
                << (g.hessian - cpu.hess).norm() / std::max(1., cpu.hess.norm())
                << ",\"residual_error\":"
                << [&] {
                     double error = 0;
                     for (auto const &[id, w] : cpu.net_wrench)
                       error = std::max(error, (g.result->net_wrench.at(id) - w).norm() /
                                              (1 + w.norm()));
                     return error;
                   }();
    }
    std::cout << '}';
  }
  std::cout << "]}\n";
}

posegen_batch_item_t moved(posegen_batch_item_t p, pose_t pose) {
  std::vector<BodyInstance> bodies;
  std::vector<EntityId> ids(p.problem.scene.entityIds().begin(),
                            p.problem.scene.entityIds().end());
  for (auto id : ids) {
    auto const &b = p.problem.scene.body(id);
    bodies.emplace_back(body_instance_config_t{
        .id = id,
        .model = b.modelPtr(),
        .frame_from_body =
            id == p.problem.candidate ? pose : b.frameFromBody()});
  }
  auto scene = std::make_shared<SceneSnapshot>(scene_snapshot_config_t{
      .frame = FrameId{3}, .bodies = std::move(bodies)});
  p.problem.scene = SceneView(scene, ids);
  return p;
}
void finite_difference(CudaPoseGenerator &gpu) {
  auto p = item();
  p.config.objective.k_wrench.setZero();
  p.config.objective.k_comp = 0;
  p.config.objective.k_reg = 0;
  p.config.objective.k_box = 0;
  p.config.objective.k_xy = 0;
  p.config.objective.k_lower = 0;
  p.config.objective.k_target = 0;
  auto pose = p.problem.scene.body(p.problem.candidate).frameFromBody();
  pose.position.z() = .25;
  p = moved(p, pose);
  auto base = gpu.solve(std::span(&p, 1))[0];
  require(base.result.has_value());
  double eps = 1e-3;
  for (int k = 0; k < 6; ++k) {
    auto plus = pose, minus = pose;
    if (k < 3) {
      plus.position[k] += eps;
      minus.position[k] -= eps;
    } else {
      auto axis = Vector3::Unit(k - 3);
      plus.orientation =
          pose.orientation * Quaternion(Eigen::AngleAxisd(eps, axis));
      minus.orientation =
          pose.orientation * Quaternion(Eigen::AngleAxisd(-eps, axis));
    }
    std::vector<posegen_batch_item_t> jobs{moved(p, plus), moved(p, minus)};
    auto r = gpu.solve(jobs);
    require(r[0].result && r[1].result);
    near(base.gradient[k], (r[0].objective - r[1].objective) / (2 * eps), 3e-3);
  }
}
void capacity_tests(cuda_capacity_t cap) {
  cap.contacts = 1;
  CudaPoseGenerator gpu(cap);
  std::vector<posegen_batch_item_t> jobs{item(), item(2)};
  auto r = gpu.solve(jobs);
  require(r[0].result.has_value());
  require(r[1].status == cuda_posegen_status_e::capacity_overflow &&
          !r[1].result);
  require(r[1].job.resource == cuda_resource_e::contacts &&
          r[1].job.required == 2);
  std::reverse(jobs.begin(), jobs.end());
  r = gpu.solve(jobs);
  require(!r[0].result && r[1].result.has_value());
  check_eval(jobs[1], r[1]);
  auto p = item(1);
  p.config.objective.k_wrench.setZero();
  p.config.objective.k_comp = 0;
  p.config.objective.k_box = 0;
  p.config.objective.k_reg = 0;
  p.config.objective.k_lower = 0;
  p.config.objective.k_potential = 1;
  p.config.trust_region.tol = 1e-5;
  auto start = p.problem.scene.body(p.problem.candidate).frameFromBody();
  start.position.z() = 2;
  p = moved(p, start);
  auto last = gpu.solve(std::span(&p, 1))[0];
  require(last.status == cuda_posegen_status_e::capacity_overflow &&
          last.result.has_value());
  require(last.result->solver.iters > 0 &&
          last.result->optimal_pose.position.allFinite());
  auto accepted = moved(p, last.result->optimal_pose);
  accepted.config.trust_region.tol = 1e6;
  auto again = gpu.solve(std::span(&accepted, 1))[0];
  require(again.result.has_value());
  near(last.objective, again.objective, 1e-5);
  near((last.gradient - again.gradient).norm(), 0, 1e-5);
}

// Exceed one graph block and one support queue wave, with a full contact
// capacity. Repeated geometry is intentional: identities must stay distinct.
void many_contacts() {
  constexpr int count = 136;
  auto p = item();
  Matrix3X nodes(3, 8);
  int i = 0;
  for (double x : {-.4, .4})
    for (double y : {-.3, .3})
      for (double z : {-.35, .35})
        nodes.col(i++) = Vector3(x, y, z);
  std::vector<geometry_config_t> geometries;
  for (int g = 0; g < count; ++g)
    geometries.push_back(dsf_vert_geometry_config_t{
        .properties = {.id = GeometryId{unsigned(g + 1)},
                       .material = {.friction = .6}},
        .nodes = nodes,
        .sharpness = 20});
  auto m = std::make_shared<BodyModel>(
      body_model_config_t{.id = BodyModelId{500},
                          .inertial = inertial_t{},
                          .geometries = std::move(geometries)});
  auto pose = p.problem.scene.body(p.problem.candidate).frameFromBody();
  auto scene = std::make_shared<SceneSnapshot>(scene_snapshot_config_t{
      .frame = FrameId{3},
      .bodies = {BodyInstance(
          {.id = EntityId{10}, .model = m, .frame_from_body = pose})}});
  p.problem.scene = SceneView(scene, {EntityId{10}});
  p.config.force_solver.max_iters = 16;
  auto cap = cuda_capacity_t::small(2);
  cap.geometries = count;
  cap.contacts = count;
  cap.incidences = count;
  CudaPoseGenerator gpu(cap);
  auto initial = gpu.solve(std::span(&p, 1))[0];
  require(initial.job.contact_count == count);
  check_eval(p, initial);
  // Fail on either side of the graph's 128-thread scan boundary. Required
  // contact capacity reports the first overflow, incidence capacity the total.
  for (unsigned limit : {127u, 128u, unsigned(count - 1)}) {
    auto limited = cap;
    limited.contacts = limit;
    CudaPoseGenerator contact_limited(limited);
    auto full = contact_limited.solve(std::span(&p, 1))[0];
    require(full.status == cuda_posegen_status_e::capacity_overflow && !full.result);
    require(full.job.resource == cuda_resource_e::contacts &&
            full.job.required == limit + 1 && full.job.capacity == limit);
    limited = cap;
    limited.incidences = limit;
    CudaPoseGenerator incidence_limited(limited);
    full = incidence_limited.solve(std::span(&p, 1))[0];
    require(full.status == cuda_posegen_status_e::capacity_overflow && !full.result);
    require(full.job.resource == cuda_resource_e::incidences &&
            full.job.required == count && full.job.capacity == limit);
  }
  p.config.trust_region.tol = 1e-8;
  p.config.trust_region.max_iters = 3;
  auto single = gpu.solve(std::span(&p, 1))[0];
  require(single.result && single.result->solver.objective_evals > 1);
  std::vector<posegen_batch_item_t> jobs{item(), p};
  auto mixed = gpu.solve(jobs)[1];
  require(single.status == mixed.status && mixed.result);
  require(single.objective == mixed.objective);
  require(single.gradient == mixed.gradient && single.hessian == mixed.hessian);
  require(single.result->optimal_pose.position ==
          mixed.result->optimal_pose.position);
  require(single.result->solver.force_solver.iters ==
          mixed.result->solver.force_solver.iters);
}

void force_graph_limits() {
  CudaPoseGenerator gpu(cuda_capacity_t::small(129));
  std::vector<posegen_batch_item_t> jobs;
  int limits[] = {1, 31, 32, 33, 64, 65, 97};
  for (int i = 0; i < 129; ++i) {
    auto p = item();
    p.request_id = i;
    p.config.force_solver.max_iters = limits[i % 7];
    p.config.force_solver.tol_abs = 1e-12;
    p.config.force_solver.tol_rel = 0;
    jobs.push_back(p);
  }
  auto mixed = gpu.solve(jobs);
  for (std::size_t i = 0; i < jobs.size(); ++i) {
    auto single = gpu.solve(std::span(&jobs[i], 1))[0];
    require(single.result && mixed[i].result);
    require(single.result->solver.force_solver.iters ==
            jobs[i].config.force_solver.max_iters);
    require(single.result->solver.force_solver.iters ==
            mixed[i].result->solver.force_solver.iters);
    require(single.objective == mixed[i].objective);
    require(single.gradient == mixed[i].gradient &&
            single.hessian == mixed[i].hessian);
  }
  // Reuse cached grids with different slot mappings and a partially filled
  // workspace, then grow again. Completed scenes must not be advanced twice.
  std::reverse(jobs.begin(), jobs.end());
  for (int count : {9, 64, 65}) {
    auto partial = gpu.solve(std::span(jobs.data(), count));
    for (std::size_t i = 0; i < partial.size(); ++i) {
      auto const &ref = mixed[jobs[i].request_id];
      require(partial[i].result.has_value());
      require(partial[i].request_id == ref.request_id);
      require(partial[i].objective == ref.objective);
      require(partial[i].gradient == ref.gradient &&
              partial[i].hessian == ref.hessian);
      require(partial[i].result->solver.force_solver.iters ==
              ref.result->solver.force_solver.iters);
    }
  }
  std::reverse(jobs.begin(), jobs.end());
  auto again = gpu.solve(jobs);
  for (std::size_t i = 0; i < jobs.size(); ++i)
    require(again[i].objective == mixed[i].objective);
}

void tests() {
  auto cap = cuda_capacity_t::small(8);
  cap.bodies = 8;
  cap.geometries = 16;
  cap.pairs = 128;
  cap.contacts = 64;
  cap.incidences = 128;
  CudaPoseGenerator gpu(cap);
  // The height cost and gradient are independent of relative candidate mass.
  // Keep force terms active, and subtract the identical zero-height objective.
  {
    std::vector<posegen_batch_item_t> height_jobs;
    for (double mass : {1., 9.}) {
      auto p = item(1);
      std::vector<BodyInstance> bodies;
      bodies.emplace_back(body_instance_config_t{
          .id = EntityId{10}, .model = model(1, false, mass),
          .frame_from_body = p.problem.scene.body(EntityId{10}).frameFromBody()});
      bodies.emplace_back(body_instance_config_t{
          .id = EntityId{2}, .model = model(1, false, 10. - mass),
          .frame_from_body = {Vector3(0, 0, .35), Quaternion::Identity()}});
      auto scene = std::make_shared<SceneSnapshot>(scene_snapshot_config_t{
          .frame = FrameId{3}, .bodies = std::move(bodies)});
      p.problem.scene = SceneView(scene, {EntityId{10}, EntityId{2}});
      p.request_id = height_jobs.size();
      p.config.objective.k_potential = 0;
      height_jobs.push_back(p);
      p.request_id = height_jobs.size();
      p.config.objective.k_potential = .13;
      height_jobs.push_back(p);
    }
    auto results = gpu.solve(height_jobs);
    for (std::size_t i = 0; i < results.size(); i += 2) {
      check_eval(height_jobs[i], results[i]);
      check_eval(height_jobs[i + 1], results[i + 1]);
      double const slope = .13 * height_jobs[i].config.objective.gravity;
      double const z = height_jobs[i].problem.scene.body(EntityId{10}).frameFromBody().position.z();
      near(results[i + 1].objective - results[i].objective, slope * z, 1e-4);
      Vector6 expected = Vector6::Zero();
      expected[2] = slope;
      near((results[i + 1].gradient - results[i].gradient - expected).norm(), 0., 1e-4);
    }
  }
  std::vector<posegen_batch_item_t> jobs;
  for (int i = 0; i < 5; ++i)
    jobs.push_back(item(i));
  jobs[1].config.objective.k_xy = 2;
  auto result = gpu.solve(jobs);
  for (std::size_t j = 0; j < jobs.size(); ++j)
    check_eval(jobs[j], result[j]);
  auto apart = item(5);
  auto apart_result = gpu.solve(std::span(&apart, 1))[0];
  check_eval(apart, apart_result);
  require(!apart_result.result->net_wrench.contains(EntityId{5}));
  // Load cases match the CPU and leave nominal scenes in the batch unchanged.
  auto robust = jobs;
  for (std::size_t j = 1; j < robust.size(); j += 2) {
    robust[j].config.objective.k_robust = .5;
    robust[j].config.objective.robust_load = .2;
  }
  auto robust_result = gpu.solve(robust);
  for (std::size_t j = 0; j < robust.size(); ++j) {
    check_eval(robust[j], robust_result[j]);
    if (j % 2) {
      require(robust_result[j].objective > result[j].objective);
      for (auto const &[id, wrench] : result[j].result->net_wrench)
        near((robust_result[j].result->net_wrench.at(id) - wrench).norm(), 0., 2e-3);
    } else {
      near(robust_result[j].objective, result[j].objective, 1e-7);
      near((robust_result[j].gradient - result[j].gradient).norm(), 0, 1e-7);
    }
  }
  auto p = item();
  p.config.objective.k_xy = 2;
  p.config.trust_region.tol = 1e-4;
  p.config.trust_region.max_iters = 50;
  auto r = gpu.solve(std::span(&p, 1))[0];
  auto cpu = PoseGenerator(p.config).solve(p.problem);
  std::cout << "trajectory status " << int(r.status) << " iters "
            << (r.result ? r.result->solver.iters : -1) << " CPU "
            << cpu.solver.iters << "\n";
  require(r.result.has_value());
  std::cout << "GPU " << r.result->optimal_pose.position.transpose() << " CPU "
            << cpu.optimal_pose.position.transpose() << "\n";
  near((r.result->optimal_pose.position - cpu.optimal_pose.position).norm(), 0,
       5e-3);
  require(r.result->solver.accepted_iters <
          r.result->solver.iters); // rejected trials occurred
  auto reordered = jobs;
  std::reverse(reordered.begin(), reordered.end());
  auto mixed = gpu.solve(reordered);
  for (std::size_t j = 0; j < jobs.size(); ++j) {
    auto single = gpu.solve(std::span(&reordered[j], 1))[0];
    require(single.request_id == mixed[j].request_id);
    near(single.objective, mixed[j].objective, 1e-7);
    near((single.gradient - mixed[j].gradient).norm(), 0, 1e-7);
  }
  force_graph_limits();
  many_contacts();
  finite_difference(gpu);
  capacity_tests(cap);
  auto limited = item();
  limited.config.trust_region.max_iters = 1;
  limited.config.trust_region.tol = 1e-8;
  require(gpu.solve(std::span(&limited, 1))[0].status ==
          cuda_posegen_status_e::iteration_limit);
  limited.config.force_solver.max_iters = 1;
  limited.config.trust_region.tol = 1e6;
  auto inner = gpu.solve(std::span(&limited, 1))[0];
  require(inner.result.has_value());
  require(!inner.result->solver.force_solver.converged &&
          inner.result->solver.force_solver.iters == 1);
  auto tiny_step = item();
  tiny_step.config.objective.k_wrench.setZero();
  tiny_step.config.objective.k_comp = 0;
  tiny_step.config.objective.k_box = 0;
  tiny_step.config.objective.k_reg = 0;
  tiny_step.config.objective.k_lower = 0;
  tiny_step.config.trust_region.tol = 1e-8;
  pose_t far_pose{Vector3(0, 0, 1e8), Quaternion::Identity()};
  tiny_step = moved(tiny_step, far_pose);
  auto precision = gpu.solve(std::span(&tiny_step, 1))[0];
  require(precision.status == cuda_posegen_status_e::precision_limit &&
          precision.result.has_value());
  require(!precision.result->solver.converged);
  auto bad_geometry = item(4);
  bad_geometry.config.hausdorff.max_iters = 1;
  auto unresolved = gpu.solve(std::span(&bad_geometry, 1))[0];
  require(unresolved.status == cuda_posegen_status_e::geometry_failure &&
          !unresolved.result);
  require(unresolved.failed_query.has_value() &&
          unresolved.failed_feature.has_value());
  require(unresolved.failed_feature->termination !=
          cuda_termination_e::converged);
  auto unsupported = item();
  auto plane = std::make_shared<BodyModel>(
      body_model_config_t{.id = BodyModelId{99},
                          .geometries = {plane_geometry_config_t{
                              .properties = {.id = GeometryId{9}}}}});
  auto const &candidate =
      unsupported.problem.scene.body(unsupported.problem.candidate);
  auto scene = std::make_shared<SceneSnapshot>(scene_snapshot_config_t{
      .frame = FrameId{3},
      .bodies = {BodyInstance({.id = candidate.id(),
                               .model = candidate.modelPtr(),
                               .frame_from_body = candidate.frameFromBody()}),
                 BodyInstance({.id = EntityId{99}, .model = plane})}});
  unsupported.problem.scene = SceneView(scene, {EntityId{10}, EntityId{99}});
  auto rejected = gpu.solve(std::span(&unsupported, 1))[0];
  require(rejected.status == cuda_posegen_status_e::unsupported_input &&
          !rejected.result);
  require(rejected.job.status == cuda_status_e::unsupported_input);
  check_eval(jobs[0], gpu.solve(std::span(&jobs[0], 1))[0]);
  require(gpu.solve({}).empty());
}
} // namespace
int main(int argc, char **argv) {
  try {
    if (cuda_devices().empty())
      return 77;
    if (argc > 1)
      workloads(argv[1]);
    else {
      tests();
      std::cout << "GPU posegen checks passed\n";
    }
  } catch (std::exception const &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
