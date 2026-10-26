#include "../posegen/hausdorff_cases.hpp"
#include "../../src/posegen/objective.hpp"
#include "../../src/cuda/runtime.hpp"
#include "../../src/cuda/workspace_access.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
#include <numbers>
#include <source_location>
#include <stacking_core/collision.hpp>
#include <stacking_core/cuda.hpp>
#include <stacking_core/geometry/dsf_vert.hpp>
#include <stacking_core/geometry/plane.hpp>
#include <stdexcept>
#include <unordered_map>

namespace {
using namespace stacking_core;
void require(bool value, std::source_location loc = std::source_location::current()) {
  if (!value)
    throw std::runtime_error("GPU geometry check failed at line " +
                             std::to_string(loc.line()));
}
void near(double a, double b, double tol = 1e-7,
          std::source_location loc = std::source_location::current()) {
  if (!std::isfinite(a) || !std::isfinite(b) ||
      std::abs(a - b) > tol * (1 + std::abs(b)))
    throw std::runtime_error("GPU/CPU mismatch at line " + std::to_string(loc.line()) +
                             ": " + std::to_string(a) + " vs " + std::to_string(b));
}
std::shared_ptr<BodyModel const> model(int count, int sharpness, double scale = 1,
                                       bool compound = false, bool degenerate = false) {
  std::vector<geometry_config_t> geometries;
  for (int g = 0; g < (compound ? 2 : 1); ++g) {
    Matrix3X nodes(3, count);
    for (int i = 0; i < count; ++i) {
      double z = 1 - 2 * (i + 0.5) / count,
             phi = i * std::numbers::pi * (3 - std::sqrt(5.));
      nodes.col(i) = degenerate
                         ? Vector3::Zero().eval()
                         : Vector3(scale * std::sqrt(1 - z * z) * std::cos(phi),
                                   .7 * scale * std::sqrt(1 - z * z) * std::sin(phi),
                                   .5 * scale * z);
    }
    pose_t local =
        degenerate
            ? pose_t{}
            : pose_t{Vector3(.15 * scale + g * .5 * scale, -.1 * scale, .05 * scale),
                     Quaternion(Eigen::AngleAxisd(.27, Vector3(1, 2, 3).normalized()))};
    geometries.push_back(dsf_vert_geometry_config_t{
        .properties = {.id = GeometryId{static_cast<unsigned>(g + 10)},
                       .body_from_geometry = local},
        .nodes = nodes,
        .sharpness = sharpness});
  }
  return std::make_shared<BodyModel>(
      body_model_config_t{.id = BodyModelId{1},
                          .inertial = inertial_t{},
                          .geometries = std::move(geometries)});
}
SceneView make_scene(std::vector<std::shared_ptr<BodyModel const>> models,
                     std::vector<pose_t> poses = {}) {
  std::vector<BodyInstance> bodies;
  std::vector<EntityId> ids;
  for (std::size_t i = 0; i < models.size(); ++i) {
    ids.push_back(EntityId{100 - 10 * i});
    bodies.emplace_back(
        body_instance_config_t{.id = ids.back(),
                               .model = models[i],
                               .frame_from_body = poses.empty() ? pose_t{} : poses[i]});
  }
  return SceneView(std::make_shared<SceneSnapshot>(scene_snapshot_config_t{
                       .frame = FrameId{4}, .bodies = std::move(bodies)}),
                   ids);
}
void upload(CudaWorkspace& w, SceneView const& s, std::vector<unsigned> tags = {}) {
  auto r = w.upload(std::vector<cuda_scene_item_t>{{1, s, tags}});
  require(r[0].status == cuda_status_e::ready);
}
cuda_query_result_t query(CudaWorkspace& w, cuda_query_t q,
                          cuda_direction_config_t c = {}) {
  return w.evaluate(std::span(&q, 1), c).at(0);
}
void check_support(CudaWorkspace& w, SceneView const& scene, unsigned body,
                   unsigned geometry, Vector3 dir) {
  cuda_query_t q;
  q.first = body;
  q.geometry_first = geometry;
  for (int i = 0; i < 3; ++i)
    q.direction[i] = dir[i];
  auto result = query(w, q);
  require(result.status == cuda_query_status_e::success);
  auto const& b = scene.body(body);
  auto const& dsf = static_cast<DsfVertGeometry const&>(
      b.model().geometry(static_cast<std::size_t>(geometry)));
  auto cpu = dsf.diffable_support(dir, b.frameFromBody());
  double position_scale = std::max(1., cpu.s.norm());
  double derivative_scale = std::max(1., cpu.ds_dx.norm());
  double pose_scale = std::max(1., cpu.ds_dq.norm());
  near(result.height, cpu.h, 2e-5);
  for (int r = 0; r < 3; ++r) {
    near(result.point_first[r] / position_scale, cpu.s[r] / position_scale, 2e-5);
    for (int c = 0; c < 3; ++c)
      near(result.ds_dx[r * 3 + c] / derivative_scale,
           cpu.ds_dx(r, c) / derivative_scale, 2e-5);
    for (int c = 0; c < 6; ++c)
      near(result.d_point_first[r * 12 + c] / pose_scale, cpu.ds_dq(r, c) / pose_scale,
           2e-5);
  }
}
bool check_contact(CudaWorkspace& w, SceneView const& scene, cuda_query_t q,
                   double tol = 2e-3, bool allow_unresolved = false) {
  auto gpu = query(w, q);
  auto const& a = scene.body(q.first);
  auto const& b = scene.body(q.second);
  collision_pair_t pair{
      {a.id(), a.model().geometry(static_cast<std::size_t>(q.geometry_first)).id()},
      {b.id(), b.model().geometry(static_cast<std::size_t>(q.geometry_second)).id()}};
  auto cpu = compute_diffable_contact(scene.snapshot(), pair);
  try {
    bool unresolved = gpu.status == cuda_query_status_e::ill_conditioned;
    if (unresolved) {
      require(allow_unresolved);
      double resolution = 32 * std::numeric_limits<float>::epsilon() *
                          std::max(cpu.point_first.norm(), cpu.point_second.norm());
      require(std::abs(cpu.gap) <= resolution);
    } else
      require(gpu.status == cuda_query_status_e::success);
    near(gpu.gap, cpu.gap, 5e-5);
    for (int r = 0; r < 3; ++r) {
      near(gpu.point_first[r], cpu.point_first[r], 5e-5);
      near(gpu.point_second[r], cpu.point_second[r], 5e-5);
      near(gpu.normal[r], cpu.normal[r], 5e-5);
      if (!unresolved)
        for (int c = 0; c < 12; ++c) {
          near(gpu.d_point_first[r * 12 + c], cpu.d_point_first(r, c), tol);
          near(gpu.d_point_second[r * 12 + c], cpu.d_point_second(r, c), tol);
          near(gpu.d_normal[r * 12 + c], cpu.d_normal(r, c), tol);
        }
    }
    if (!unresolved)
      for (int c = 0; c < 12; ++c)
        near(gpu.d_gap[c], cpu.d_gap[c], tol);
    return !unresolved;
  } catch (std::exception const& e) {
    Vector3 delta = cpu.point_first - cpu.point_second;
    throw std::runtime_error(
        std::string(e.what()) + "; pair " + std::to_string(q.first) + ":" +
        std::to_string(q.geometry_first) + "-" + std::to_string(q.second) + ":" +
        std::to_string(q.geometry_second) +
        "; GPU residual=" + std::to_string(gpu.residual) + " CPU residual=" +
        std::to_string((delta - cpu.normal * delta.dot(cpu.normal)).norm()) +
        " gap=" + std::to_string(gpu.gap) +
        " termination=" + std::to_string(int(gpu.termination)));
  }
}
void check_pairs(CudaWorkspace& w, SceneView const& scene, double margin) {
  auto expected = bounding_volume_middle_phase(
      scene, bounding_volume_broad_phase(scene, margin), margin);
  auto actual = w.detect_pairs(margin);
  require(actual.jobs[0].status == cuda_status_e::ready);
  require(actual.pairs[0].size() == expected.size());
  auto packed = w.download();
  for (std::size_t p = 0; p < expected.size(); ++p) {
    auto a = packed.geometries[actual.pairs[0][p].first];
    auto b = packed.geometries[actual.pairs[0][p].second];
    require(scene.body(a.body).id() == expected[p].first.entity);
    require(scene.body(b.body).id() == expected[p].second.entity);
    require(scene.body(a.body)
                .model()
                .geometry(static_cast<std::size_t>(a.geometry))
                .id() == expected[p].first.geometry);
    require(scene.body(b.body)
                .model()
                .geometry(static_cast<std::size_t>(b.geometry))
                .id() == expected[p].second.geometry);
  }
}
pose_t perturb(pose_t p, int c, double delta) {
  if (c < 3)
    p.position[c] += delta;
  else
    p.orientation =
        p.orientation * Quaternion(Eigen::AngleAxisd(delta, Vector3::Unit(c - 3)));
  return p;
}
void compound_targets() {
  namespace fixture = stacking_core::hausdorff_test;
  CudaContext context;
  auto w = context.create_workspace(cuda_capacity_t::small(1));
  auto arms = fixture::arms();
  auto target = fixture::model({arms[0], arms[1]});
  auto stone = fixture::stone();
  cuda_query_t q;
  q.kind = cuda_query_kind_e::hausdorff;
  q.second = 1;
  for (auto const &test : fixture::cases()) {
    pose_t pose{test.position, Quaternion::Identity()};
    auto scene = make_scene({target, stone}, {{}, pose});
    upload(*w, scene);
    auto result = query(*w, q);
    auto cpu = posegen_detail::compute_hausdorff(scene.body(0), scene.body(1), {});
    require(result.status == cuda_query_status_e::success);
    require(result.geometry_first == test.component);
    require(test.contained ? result.gap > .1 : result.gap < -.2);
    near(result.gap, cpu.gap, 2e-5);
    for (int c = 0; c < 6; ++c)
      near(result.d_gap[6 + c], cpu.d_gap[c], 2e-4);
    if (!test.contained) {
      require(result.termination == cuda_termination_e::converged);
      // Check both target and candidate pose columns of the selected component.
      for (int c = 0; c < 12; ++c) {
        double h = 2e-3;
        std::vector<pose_t> plus{{}, pose}, minus = plus;
        plus[c / 6] = perturb(plus[c / 6], c % 6, h);
        minus[c / 6] = perturb(minus[c / 6], c % 6, -h);
        upload(*w, make_scene({target, stone}, plus));
        auto rp = query(*w, q);
        upload(*w, make_scene({target, stone}, minus));
        auto rm = query(*w, q);
        require(rp.status == cuda_query_status_e::success && rm.status == cuda_query_status_e::success);
        require(rp.geometry_first == test.component && rm.geometry_first == test.component);
        near((rp.gap - rm.gap) / (2 * h), result.d_gap[c], 3e-3);
      }
    }
    auto reversed = fixture::model({arms[1], arms[0]});
    upload(*w, make_scene({reversed, stone}, {{}, pose}));
    auto reordered = query(*w, q);
    require(reordered.status == cuda_query_status_e::success);
    require(reordered.geometry_first == 1 - test.component);
    near(reordered.gap, result.gap, 2e-5);
    // Identical alternatives select the first geometry deterministically.
    auto duplicate = fixture::model({arms[test.component], arms[test.component]});
    upload(*w, make_scene({duplicate, stone}, {{}, pose}));
    auto tied = query(*w, q);
    require(tied.status == cuda_query_status_e::success && tied.geometry_first == 0);
    near(tied.gap, result.gap, 2e-5);
  }
}
void simulation_queries() {
  using namespace stacking_core::cuda_detail;
  CudaContext context;
  auto w = context.create_workspace(cuda_capacity_t::small(1));
  Buffer<cuda_query_t> queries(1);
  Buffer<contact_query_result_t> results(1);
  Buffer<unsigned> indices(1), counts(3);
  for (int count : {12, 33, 64})
    for (int sharpness : {6, 20, 24})
      for (double distance : {.3, 2.5}) {
        auto m = model(count, sharpness, 1, true);
        auto scene = make_scene(
            {m, m},
            {{Vector3(10, -4, .3), Quaternion::Identity()},
             {Vector3(10 + distance, -3.8, .4),
              Quaternion(Eigen::AngleAxisd(.2, Vector3::UnitY()))}});
        upload(*w, scene);
        cuda_query_t q;
        q.kind = cuda_query_kind_e::contact;
        q.second = 1;
        q.geometry_first = 1;
        auto reference = query(*w, q);
        workspace_access_t::run(*w, [&](scene_data_t data, cuda_body_t *,
                                       cudaStream_t stream) {
          data.batch = 1;
          queries.upload(std::span(&q, 1), stream);
          indices.upload(std::vector<unsigned>{0}, stream);
          counts.upload(std::vector<unsigned>{0, 1, 0}, stream);
          launch_contact_queries(data, queries.get(), results.get(),
                                 {indices.get(), counts.get(), 1, 0, 0}, stream);
          auto result = results.download(stream).front();
          require(result.status == cuda_query_status_e::success ||
                  result.status == cuda_query_status_e::ill_conditioned);
          require(result.termination == reference.termination);
          near(result.gap, reference.gap, 2e-6);
          near(result.residual, reference.residual, 2e-6);
          for (int r = 0; r < 3; ++r) {
            near(result.point_first[r], reference.point_first[r], 2e-6);
            near(result.point_second[r], reference.point_second[r], 2e-6);
            near(result.normal[r], reference.normal[r], 2e-6);
          }
        });
      }
}
void synthetic() {
  simulation_queries();
  CudaContext context;
  auto w = context.create_workspace(cuda_capacity_t::small(2));
  pose_t p{Vector3(.3, -.8, 1.1),
           Quaternion(Eigen::AngleAxisd(.5, Vector3(1, 3, -2).normalized()))};
  for (int count : {6, 8, 30, 32, 33, 48, 64})
    for (int sharpness : {2, 10, 20, 24})
      for (double scale : {1e-4, 1., 1e4}) {
        auto scene = make_scene({model(count, sharpness, scale)}, {p});
        upload(*w, scene);
        check_support(*w, scene, 0, 0, Vector3(.3, -.7, 1.2));
        check_support(*w, scene, 0, 0, Vector3(-1., .1, .2));
      }
  // Support derivatives against independent perturbations of direction and pose.
  auto support_model = model(33, 20);
  auto support_scene = make_scene({support_model}, {p});
  upload(*w, support_scene);
  cuda_query_t support_query;
  support_query.direction[0] = .3;
  support_query.direction[1] = -.7;
  support_query.direction[2] = 1.2;
  auto support_result = query(*w, support_query);
  for (int c = 0; c < 9; ++c) {
    double h = 2e-3;
    auto qp = support_query, qm = support_query;
    cuda_query_result_t rp, rm;
    if (c < 3) {
      qp.direction[c] += h;
      qm.direction[c] -= h;
      rp = query(*w, qp);
      rm = query(*w, qm);
    } else {
      upload(*w, make_scene({support_model}, {perturb(p, c - 3, h)}));
      rp = query(*w, qp);
      upload(*w, make_scene({support_model}, {perturb(p, c - 3, -h)}));
      rm = query(*w, qm);
      upload(*w, support_scene);
    }
    for (int r = 0; r < 3; ++r)
      near((rp.point_first[r] - rm.point_first[r]) / (2 * h),
           c < 3 ? support_result.ds_dx[r * 3 + c]
                 : support_result.d_point_first[r * 12 + c - 3],
           5e-4);
  }
  auto a = model(48, 20), b = model(33, 20);
  std::vector<pose_t> poses{
      p, pose_t{p.position + Vector3(3.2, .2, -.1),
                Quaternion(Eigen::AngleAxisd(-.3, Vector3::UnitY()))}};
  auto scene = make_scene({a, b}, poses);
  upload(*w, scene);
  cuda_query_t contact;
  contact.kind = cuda_query_kind_e::contact;
  contact.second = 1;
  check_contact(*w, scene, contact);
  auto analytic = query(*w, contact);
  require(analytic.status == cuda_query_status_e::success);
  // Independent central differences through complete reoptimized GPU contacts.
  cuda_direction_config_t tight;
  tight.dir_tol = 1e-6;
  tight.max_iters = 100;
  analytic = query(*w, contact, tight);
  for (int c = 0; c < 12; ++c) {
    auto plus = poses, minus = poses;
    double h = 2e-3;
    plus[c / 6] = perturb(plus[c / 6], c % 6, h);
    minus[c / 6] = perturb(minus[c / 6], c % 6, -h);
    upload(*w, make_scene({a, b}, plus));
    auto rp = query(*w, contact, tight);
    upload(*w, make_scene({a, b}, minus));
    auto rm = query(*w, contact, tight);
    require(rp.status == cuda_query_status_e::success &&
            rm.status == cuda_query_status_e::success);
    near((rp.gap - rm.gap) / (2 * h), analytic.d_gap[c], 2e-3);
    for (int r = 0; r < 3; ++r) {
      near((rp.point_first[r] - rm.point_first[r]) / (2 * h),
           analytic.d_point_first[r * 12 + c], 5e-3);
      near((rp.point_second[r] - rm.point_second[r]) / (2 * h),
           analytic.d_point_second[r * 12 + c], 5e-3);
      near((rp.normal[r] - rm.normal[r]) / (2 * h), analytic.d_normal[r * 12 + c],
           1e-3);
    }
  }
  // Penetration and near separation, both pair orientations.
  for (double distance : {.1, 1.5, 2., 3.}) {
    poses[1].position = p.position + Vector3(distance, .2, .1);
    scene = make_scene({a, b}, poses);
    upload(*w, scene);
    check_contact(*w, scene, contact);
    auto reversed = contact;
    reversed.first = 1;
    reversed.second = 0;
    check_contact(*w, scene, reversed);
  }
  auto compound = model(32, 20, 1, true);
  auto target = model(64, 20, 3, true);
  scene = make_scene({target, compound}, {pose_t{}, p});
  upload(*w, scene);
  cuda_query_t haus;
  haus.kind = cuda_query_kind_e::hausdorff;
  haus.second = 1;
  auto gpu = query(*w, haus);
  auto cpu = posegen_detail::compute_hausdorff(scene.body(0), scene.body(1), {});
  require(gpu.status == cuda_query_status_e::success);
  near(gpu.gap, cpu.gap, 2e-5);
  for (int r = 0; r < 3; ++r) {
    near(gpu.normal[r], cpu.normal[r], 2e-5);
    near(gpu.point_first[r], cpu.point_target[r], 2e-5);
    near(gpu.point_second[r], cpu.point_candidate[r], 2e-5);
  }
  for (int c = 0; c < 6; ++c)
    near(gpu.d_gap[c + 6], cpu.d_gap[c], 2e-5);
  // The compound case can terminate at its iteration budget. Finite differences
  // of the optimized value require a smooth, converged feature instead.
  target = model(6, 2, 3);
  compound = model(6, 2, .4);
  scene = make_scene({target, compound}, {pose_t{}, p});
  upload(*w, scene);
  gpu = query(*w, haus);
  require(gpu.termination == cuda_termination_e::converged);
  for (int c = 0; c < 6; ++c) {
    double h = 2e-3;
    upload(*w, make_scene({target, compound}, {pose_t{}, perturb(p, c, h)}));
    auto rp = query(*w, haus);
    upload(*w, make_scene({target, compound}, {pose_t{}, perturb(p, c, -h)}));
    auto rm = query(*w, haus);
    near((rp.gap - rm.gap) / (2 * h), gpu.d_gap[c + 6], 2e-3);
  }
  upload(*w, scene);
  check_pairs(*w, scene, .1);
  cuda_query_t ground;
  ground.kind = cuda_query_kind_e::ground;
  ground.first = 1;
  ground.bound = .2;
  auto g = query(*w, ground);
  require(cuda_contact_check_passed(g));
  near(g.gap, g.point_first[2] - .2, 1e-6);
  near(g.normal[2], 1, 1e-6);
  for (int c = 0; c < 6; ++c)
    near(g.d_gap[c], g.d_point_first[24 + c], 1e-6);
  cuda_query_t box;
  box.kind = cuda_query_kind_e::box;
  box.first = 1;
  box.direction[0] = 1;
  box.direction[2] = 0;
  box.bound = -1;
  auto bx = query(*w, box);
  near(bx.gap, bx.point_first[0] + 1, 1e-6);
  for (int c = 0; c < 6; ++c)
    near(bx.d_gap[c], bx.d_point_first[c], 1e-6);
  for (auto q : {ground, box}) {
    auto result = query(*w, q);
    for (int c = 0; c < 6; ++c) {
      double h = 2e-3;
      upload(*w, make_scene({target, compound}, {pose_t{}, perturb(p, c, h)}));
      auto rp = query(*w, q);
      upload(*w, make_scene({target, compound}, {pose_t{}, perturb(p, c, -h)}));
      auto rm = query(*w, q);
      near((rp.gap - rm.gap) / (2 * h), result.d_gap[c], 5e-4);
    }
    upload(*w, scene);
  }
  ground.direction[0] = 1;
  ground.direction[1] = 0;
  ground.direction[2] = 1;
  ground.bound = .2;
  g = query(*w, ground);
  require(cuda_contact_check_passed(g));
  near(g.gap, (g.point_first[0] + g.point_first[2] - .2) /
              std::sqrt(2.), 2e-6);
  near(g.normal[0], 1 / std::sqrt(2.), 1e-6);
  for (int c = 0; c < 6; ++c)
    near(g.d_gap[c], (g.d_point_first[c] + g.d_point_first[24 + c]) /
                         std::sqrt(2.), 2e-6);
  auto scaled = ground;
  for (float &component : scaled.direction) component *= 2;
  scaled.bound *= 2;
  near(query(*w, scaled).gap, g.gap, 2e-6);
  ground.direction[0] = 0;
  ground.direction[2] = 0;
  require(query(*w, ground).status == cuda_query_status_e::invalid_input);
  box.bound = 100;
  require(query(*w, box).gap == 0);
  auto bad = contact;
  bad.job = 77;
  require(query(*w, bad).status == cuda_query_status_e::invalid_input);
  bad = contact;
  bad.job = 1;
  require(query(*w, bad).status == cuda_query_status_e::inactive_job);
  tight.max_iters = 1;
  tight.dir_tol = 1e-14;
  auto unfinished = query(*w, contact, tight);
  require(unfinished.termination == cuda_termination_e::iteration_limit);
  require(!cuda_contact_check_passed(unfinished));
  // A CPU overlap narrower than an FP32 ulp must survive the broad phase.
  double span = a->boundingVolume().maximum().x() - a->boundingVolume().minimum().x();
  auto touching = make_scene(
      {a, a}, {pose_t{}, pose_t{Vector3(span - 1e-9, 0, 0), Quaternion::Identity()}});
  upload(*w, touching);
  require(!bounding_volume_broad_phase(touching, 0).empty());
  require(!w->detect_pairs(0).pairs[0].empty());
  // Candidate orientation and exclusion use SceneView indices, not sorted IDs.
  auto triple = make_scene({a, a, a});
  upload(*w, triple, {1, 0, 2});
  auto selected = w->detect_pairs(.1, 2, 1);
  require(selected.pairs[0].size() == 1);
  auto packed = w->download();
  require(packed.geometries[selected.pairs[0][0].second].body == 0);
  require(packed.geometries[selected.pairs[0][0].first].body == 1);
  auto plane = std::make_shared<BodyModel>(body_model_config_t{
      .id = BodyModelId{2},
      .geometries = {plane_geometry_config_t{.properties = {.id = GeometryId{9}}}}});
  upload(*w, make_scene({plane, a}));
  require(query(*w, cuda_query_t{}).status ==
          cuda_query_status_e::unsupported_geometry);
  require(w->detect_pairs().jobs[0].status == cuda_status_e::unsupported_input);
  bool rejected = false;
  try {
    cuda_direction_config_t invalid;
    invalid.radius_init = 0;
    (void)w->evaluate({}, invalid);
  } catch (std::invalid_argument const&) {
    rejected = true;
  }
  require(rejected);
  auto zero = model(8, 2, 1, false, true);
  upload(*w, make_scene({zero, zero}));
  require(query(*w, contact).status == cuda_query_status_e::ill_conditioned);
  check_support(*w, make_scene({zero, zero}), 0, 0, Vector3::UnitX());
  auto cap = cuda_capacity_t::small(2);
  cap.pairs = 1;
  auto limited = context.create_workspace(cap);
  auto crowded = make_scene({compound, compound, compound});
  (void)limited->upload(std::vector<cuda_scene_item_t>{
      {1, crowded, {}}, {2, make_scene({compound}), {}}});
  auto overflow = limited->detect_pairs(.1);
  require(overflow.jobs[0].status == cuda_status_e::capacity_overflow &&
          overflow.pairs[0].empty());
  require(overflow.jobs[1].status == cuda_status_e::ready && overflow.pairs[1].empty());
  require(query(*limited, contact).status == cuda_query_status_e::inactive_job);
  upload(*limited, make_scene({a}));
  require(query(*limited, cuda_query_t{}).status == cuda_query_status_e::success);
}
void recorded(char const* path) {
  std::ifstream input(path);
  require(bool(input));
  unsigned count;
  input >> count;
  std::unordered_map<unsigned, std::shared_ptr<BodyModel const>> models;
  for (unsigned i = 0; i < count; ++i) {
    unsigned id, n;
    input >> id >> n;
    std::vector<geometry_config_t> geometries;
    for (unsigned g = 0; g < n; ++g) {
      unsigned nodes;
      int sharpness;
      double epsilon;
      input >> nodes >> sharpness >> epsilon;
      require(sharpness >= 2 && sharpness < 25);
      Matrix3X points(3, nodes);
      for (unsigned k = 0; k < nodes; ++k)
        for (int r = 0; r < 3; ++r)
          input >> points(r, k);
      geometries.push_back(
          dsf_vert_geometry_config_t{.properties = {.id = GeometryId{g + 1}},
                                     .nodes = points,
                                     .sharpness = sharpness,
                                     .epsilon = epsilon});
    }
    models[id] = std::make_shared<BodyModel>(
        body_model_config_t{.id = BodyModelId{id},
                            .inertial = inertial_t{},
                            .geometries = std::move(geometries)});
  }
  unsigned scenes;
  input >> scenes;
  CudaContext context;
  auto w = context.create_workspace(cuda_capacity_t::small());
  std::size_t contacts = 0, derivatives = 0;
  for (unsigned i = 0; i < scenes; ++i) {
    unsigned n;
    input >> n;
    std::vector<BodyInstance> bodies;
    std::vector<EntityId> ids;
    for (unsigned j = 0; j < n; ++j) {
      unsigned model_id, id;
      double v[7];
      input >> model_id >> id;
      for (double& x : v)
        input >> x;
      ids.push_back(EntityId{id});
      bodies.emplace_back(body_instance_config_t{
          .id = ids.back(),
          .model = models.at(model_id),
          .frame_from_body = {Vector3(v[0], v[1], v[2]),
                              Quaternion(v[6], v[3], v[4], v[5])}});
    }
    require(bool(input));
    auto snapshot = std::make_shared<SceneSnapshot>(
        scene_snapshot_config_t{.frame = FrameId{1}, .bodies = std::move(bodies)});
    SceneView scene(snapshot, ids);
    upload(*w, scene);
    check_pairs(*w, scene, .1);
    auto pairs = w->detect_pairs(.1);
    auto packed = w->download();
    for (auto pair : pairs.pairs[0]) {
      auto a = packed.geometries[pair.first], b = packed.geometries[pair.second];
      cuda_query_t q;
      q.kind = cuda_query_kind_e::contact;
      q.first = a.body;
      q.second = b.body;
      q.geometry_first = a.geometry;
      q.geometry_second = b.geometry;
      derivatives += check_contact(*w, scene, q, 2e-3, true);
      ++contacts;
    }
    for (unsigned j = 0; j < n; ++j)
      for (unsigned g = 0; g < scene.body(j).model().geometryCount(); ++g)
        check_support(*w, scene, j, g, Vector3(.3, -.7, 1.2));
  }
  require(contacts > 0);
  std::cout << scenes << " recorded scenes, " << contacts
            << " CPU/GPU feature comparisons; " << derivatives
            << " derivative comparisons; " << (contacts - derivatives)
            << " unresolved derivatives\n";
}
} // namespace
int main(int argc, char** argv) {
  try {
    if (cuda_devices().empty())
      return 77;
    if (argc == 2)
      recorded(argv[1]);
    else {
      synthetic();
      compound_targets();
      std::cout << "GPU support, contacts, target, finite differences and pair checks "
                   "passed\n";
    }
  } catch (std::exception const& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
