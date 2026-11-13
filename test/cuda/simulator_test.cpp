#include <fstream>
#include <iostream>
#include <source_location>
#include <stacking_core/simulation/cuda_simulator.hpp>
#include <stacking_core/simulation/simulator.hpp>
#include <stdexcept>
using namespace stacking_core;
void check_simulation_math();
namespace {
void require(bool value,
             std::source_location loc = std::source_location::current()) {
  if (!value)
    throw std::runtime_error("CUDA simulator check line " +
                             std::to_string(loc.line()));
}
std::shared_ptr<BodyModel const> stone(bool offset = false,
                                       bool ellipse = false,
                                       Vector3 center = Vector3::Zero()) {
  Matrix3X nodes(3, 6);
  for (int i = 0; i < 3; ++i) {
    nodes.col(2 * i) = .5 * Vector3::Unit(i);
    nodes.col(2 * i + 1) = -nodes.col(2 * i);
  }
  if (ellipse) {
    nodes.row(0) *= .8;
    nodes.row(1) *= 1.2;
  }
  nodes.colwise() += center;
  inertial_t inertial;
  inertial.mass = 2;
  inertial.inertia = Vector3(.3, .4, .5).asDiagonal();
  if (offset)
    inertial.body_from_inertial = {
        Vector3(.1, -.03, .02),
        Quaternion(Eigen::AngleAxisd(.3, Vector3::UnitY()))};
  return std::make_shared<BodyModel>(body_model_config_t{
      BodyModelId{1},
      inertial,
      {dsf_vert_geometry_config_t{
          .properties = {.id = GeometryId{1}, .material = {.friction = .6}},
          .nodes = nodes,
          .sharpness = 2}}});
}
std::shared_ptr<SceneSnapshot const> scene(int count = 1, double height = .49,
                                           bool offset = false,
                                           bool ground = true,
                                           bool ellipse = false) {
  std::vector<BodyInstance> bodies;
  if (ground) {
    auto model = std::make_shared<BodyModel>(body_model_config_t{
        BodyModelId{2},
        std::nullopt,
        {plane_geometry_config_t{
            .properties = {.id = GeometryId{2},
                           .material = {.friction = .6}}}}});
    bodies.emplace_back(body_instance_config_t{
        EntityId{1}, model, {}, {}, mobility_e::static_body});
  }
  auto model = stone(offset, ellipse);
  for (int i = 0; i < count; ++i)
    bodies.emplace_back(body_instance_config_t{
        EntityId{unsigned(2 + i)},
        model,
        {Vector3(0, 0, height + i * .99), Quaternion::Identity()},
        {},
        mobility_e::dynamic});
  return std::make_shared<SceneSnapshot>(
      scene_snapshot_config_t{FrameId{1}, std::move(bodies)});
}
void close(SceneSnapshot const &a, SceneSnapshot const &b, double tol = 3e-4) {
  require(a.bodyCount() == b.bodyCount());
  for (std::size_t i = 0; i < a.bodyCount(); ++i) {
    auto const &x = a.body(i), &y = b.body(i);
    double pos =
        (x.frameFromBody().position - y.frameFromBody().position).norm();
    double vel = (x.motion().linear - y.motion().linear).norm();
    double ang = (x.motion().angular - y.motion().angular).norm();
    if (pos > tol || vel > tol || ang > tol)
      std::cerr << "diff body " << i << " pos " << pos << " vel " << vel
                << " ang " << ang << '\n';
    require(pos < tol && vel < tol && ang < tol);
    require(x.frameFromBody().orientation.angularDistance(
                y.frameFromBody().orientation) < tol);
    require(x.mobility() == y.mobility());
  }
}
void parity(CudaSimulator &gpu, cuda_simulation_problem_t p,
            double tol = 3e-4) {
  auto result = gpu.run(std::span(&p, 1))[0];
  require(result.snapshot != nullptr &&
          result.status == cuda_simulation_status_e::complete);
  Simulator cpu(p.config);
  auto expected = cpu.step_n(*p.scene, p.phases[0].dt, p.phases[0].steps);
  close(*result.snapshot, *expected.snapshot, tol);
  require(result.contacts.size() == expected.contacts.size());
  require(result.phases[0].steps == p.phases[0].steps);
  for (std::size_t i = 0; i < result.contacts.size(); ++i)
    require(std::abs(result.contacts[i].feature.gap -
                     expected.contacts[i].feature.gap) < tol);
}
void separated_pair_and_failure_diagnostic() {
  std::ifstream input(SIMULATION_FAILED_PAIR);
  std::vector<BodyInstance> bodies;
  for (unsigned i = 0; i < 2; ++i) {
    int count, sharpness;
    double epsilon, pose[7];
    input >> count >> sharpness >> epsilon;
    for (auto &x : pose)
      input >> x;
    Matrix3X nodes(3, count);
    for (int n = 0; n < count; ++n)
      for (int r = 0; r < 3; ++r)
        input >> nodes(r, n);
    require(bool(input));
    auto model = std::make_shared<BodyModel>(
        body_model_config_t{.id = BodyModelId{i + 1},
                            .inertial = inertial_t{},
                            .geometries = {dsf_vert_geometry_config_t{
                                .properties = {.id = GeometryId{1}},
                                .nodes = nodes,
                                .sharpness = sharpness,
                                .epsilon = epsilon}}});
    bodies.emplace_back(body_instance_config_t{
        .id = EntityId{i + 1},
        .model = model,
        .frame_from_body = {Vector3(pose[0], pose[1], pose[2]),
                            Quaternion(pose[6], pose[3], pose[4], pose[5])}});
  }
  cuda_simulation_problem_t p;
  p.scene = std::make_shared<SceneSnapshot>(
      scene_snapshot_config_t{FrameId{1}, std::move(bodies)});
  p.phases = {{.steps = 1}, {.steps = 1}};
  p.config.contact.detection_margin = .01;
  CudaSimulator gpu(cuda_capacity_t::small(2));
  auto neighbor = p;
  neighbor.request_id = 1;
  neighbor.scene = scene(1, 10, false, false);
  auto out = gpu.run(std::vector{p, neighbor});
  // The recorded unconverged query is safely separated from the margin.
  require(out[0].status == cuda_simulation_status_e::complete &&
          out[0].snapshot && !out[0].geometry_failure &&
          out[0].contacts.empty());
  Simulator cpu(p.config);
  auto reference = cpu.step_n(*p.scene, .01, 2);
  close(*out[0].snapshot, *reference.snapshot, 1e-6);
  // Enlarging the contact margin includes this same pair. Direction
  // convergence must still be required, and the failure remains diagnosable.
  p.config.contact.detection_margin = .3;
  out = gpu.run(std::vector{p, neighbor});
  require(out[0].status == cuda_simulation_status_e::geometry_failure);
  require(!out[0].snapshot && out[0].geometry_failure.has_value());
  auto const &f = *out[0].geometry_failure;
  require(f.phase == 0 && f.step == 1 && f.direction_query);
  require(f.pair.first.entity == EntityId{1} &&
          f.pair.second.entity == EntityId{2});
  require(f.query.status == cuda_query_status_e::success &&
          f.query.termination == cuda_termination_e::iteration_limit);
  require(f.query.iters == 50 && f.query.residual > 1e-6 && f.query.gap > .2);
  close(*f.snapshot, *p.scene, 1e-6);
  require(f.pose_first[0] ==
          float(p.scene->body(0).frameFromBody().position.x()));
  require(out[1].status == cuda_simulation_status_e::complete &&
          !out[1].geometry_failure);
  auto valid = gpu.run(std::span(&neighbor, 1));
  require(valid[0].snapshot && !valid[0].geometry_failure);
}
void large_mixed_batch() {
  // More than one assembly tile, with real contacts late in the pair list.
  // Eleven separated two-stone stacks keep the CPU reference well conditioned.
  auto input = scene(22);
  std::vector<BodyInstance> bodies;
  for (std::size_t i = 1; i < input->bodyCount(); ++i) {
    auto const &b = input->body(i);
    auto pose = b.frameFromBody();
    pose.position = Vector3(2 * ((i - 1) % 11), 0, .49 + .99 * ((i - 1) / 11));
    bodies.emplace_back(body_instance_config_t{
        b.id(), b.modelPtr(), pose, b.motion(), b.mobility()});
  }
  bodies.push_back(input->body(0)); // Ground after the DSFs exercises reversal.
  cuda_simulation_problem_t a;
  a.scene = std::make_shared<SceneSnapshot>(
      scene_snapshot_config_t{FrameId{1}, std::move(bodies)});
  a.phases = {{.dt = .002, .steps = 1}};
  auto b = a;
  b.request_id = 1;
  b.config.contact.model = simulation_contact_model_e::limit_surface_4d;
  b.phases[0].steps = 4;
  auto empty = a;
  empty.request_id = 2;
  empty.scene = scene(1, 10, false, false);
  empty.phases[0].steps = 2;
  auto cap = cuda_capacity_t::small(3);
  CudaSimulator gpu(cap);
  parity(gpu, a);
  parity(gpu, b);
  auto single_a = gpu.run(std::span(&a, 1))[0];
  auto single_b = gpu.run(std::span(&b, 1))[0];
  auto mixed = gpu.run(std::vector{b, empty, a});
  require(mixed[0].snapshot && mixed[1].snapshot && mixed[2].snapshot);
  close(*mixed[0].snapshot, *single_b.snapshot, 1e-9);
  close(*mixed[2].snapshot, *single_a.snapshot, 1e-9);
  require(mixed[0].contacts.size() == single_b.contacts.size() &&
          mixed[2].contacts.size() == single_a.contacts.size());
  require(mixed[0].phases[0].steps == 4 && mixed[2].phases[0].steps == 1);
  cap.incidences = 1;
  CudaSimulator limited(cap);
  auto rejected = limited.run(std::vector{a, empty});
  require(rejected[0].status == cuda_simulation_status_e::capacity_overflow &&
          rejected[0].job.resource == cuda_resource_e::incidences &&
          rejected[0].job.required == 2 && !rejected[0].snapshot);
  require(rejected[1].status == cuda_simulation_status_e::complete);
}
// A near-spherical DSF rolling along x. Its circular patch has arbitrary,
// flipping axes; the scene-frame warm start must keep it rolling straight.
void rolling_ball_6d() {
  double const p = (1 + std::sqrt(5.0)) / 2;
  Matrix3X nodes(3, 12);
  nodes << 0, 0, 0, 0, 1, -1, 1, -1, p, p, -p, -p, 1, -1, 1, -1, p, p, -p, -p,
      0, 0, 0, 0, p, p, -p, -p, 0, 0, 0, 0, 1, -1, 1, -1;
  nodes *= .05 / std::sqrt(1 + p * p);
  auto ball = std::make_shared<BodyModel>(body_model_config_t{
      BodyModelId{3},
      inertial_t{.mass = 1, .inertia = .001 * Matrix3::Identity()},
      {dsf_vert_geometry_config_t{
          .properties = {.id = GeometryId{1}, .material = {.friction = .6}},
          .nodes = nodes,
          .sharpness = 4}}});
  double const radius = .0523;
  cuda_simulation_problem_t problem;
  problem.scene = std::make_shared<SceneSnapshot>(scene_snapshot_config_t{
      FrameId{1},
      {scene()->body(0),
       BodyInstance(body_instance_config_t{
           EntityId{2},
           ball,
           {Vector3(0, 0, radius), Quaternion::Identity()},
           {Vector3(.5, 0, 0), Vector3(0, .5 / radius, 0)},
           mobility_e::dynamic})}});
  problem.config.contact.model = simulation_contact_model_e::limit_surface_6d;
  problem.phases = {{.dt = .01, .steps = 50}};
  CudaSimulator gpu(cuda_capacity_t::small(1));
  auto result = gpu.run(std::span(&problem, 1))[0];
  require(result.snapshot != nullptr);
  auto const &rolled = result.snapshot->body(EntityId{2});
  require(rolled.frameFromBody().position.x() > .1);
  require(std::abs(rolled.frameFromBody().position.y()) < 1e-5);
  parity(gpu, problem, 1e-3);
}
// Geometry cache slots belong to instances, not shared models. Exercise local
// transforms, multiple geometries, different body poses, and padded batch rows.
void compound_instances() {
  Matrix3X nodes(3, 6);
  for (int a = 0; a < 3; ++a) {
    nodes.col(2 * a) = .2 * Vector3::Unit(a);
    nodes.col(2 * a + 1) = -nodes.col(2 * a);
  }
  auto left = dsf_vert_geometry_config_t{
      .properties = {.id = GeometryId{1},
                     .body_from_geometry = {Vector3(-.3, 0, 0),
                         Quaternion(Eigen::AngleAxisd(.3, Vector3::UnitZ()))},
                     .material = {.friction = .6}},
      .nodes = nodes, .sharpness = 2};
  auto right = left;
  right.properties.id = GeometryId{2};
  right.properties.body_from_geometry.position.x() = .3;
  auto model = std::make_shared<BodyModel>(body_model_config_t{
      BodyModelId{9}, inertial_t{.mass = 2, .inertia = .1 * Matrix3::Identity()},
      {left, right}});
  std::vector<BodyInstance> bodies{scene()->body(0)};
  for (unsigned n = 0; n < 2; ++n)
    bodies.emplace_back(body_instance_config_t{
        EntityId{n + 2}, model,
        {Vector3(2.0 * n, 0, .19),
         Quaternion(Eigen::AngleAxisd(.4 * n, Vector3::UnitZ()))},
        {}, mobility_e::dynamic});
  cuda_simulation_problem_t problem;
  problem.config.contact.model = simulation_contact_model_e::limit_surface_6d;
  problem.scene = std::make_shared<SceneSnapshot>(
      scene_snapshot_config_t{FrameId{1}, bodies});
  problem.phases = {{.dt = .002, .steps = 20}};
  auto cap = cuda_capacity_t::small(2);
  CudaSimulator gpu(cap);
  parity(gpu, problem, 2e-3);
  auto single = gpu.run(std::span(&problem, 1))[0];
  auto shorter = problem;
  shorter.request_id = 1;
  shorter.scene = scene();
  shorter.phases[0].steps = 1;
  auto batch = gpu.run(std::vector{shorter, problem});
  require(batch[1].snapshot && single.snapshot);
  close(*batch[1].snapshot, *single.snapshot, 1e-9);
  require(single.contacts.size() == 4 && batch[1].contacts.size() == 4);
}
// Exercise contact tiles and both 6D projection groups across their strides.
// Separated stones with linear and angular kicks have an independent CPU
// reference, while each job contains more than one block's worth of contacts.
void projection_contact_strides() {
  auto cap = cuda_capacity_t::small(1);
  cap.bodies = cap.geometries = 258;
  cap.pairs = 258 * 257 / 2;
  CudaSimulator gpu(cap);
  for (int count : {31, 32, 33, 127, 128, 129, 257}) {
    auto input = scene(count, .49, false, true, true);
    std::vector<BodyInstance> bodies{input->body(0)};
    for (int i = 0; i < count; ++i) {
      auto const &b = input->body(i + 1);
      auto pose = b.frameFromBody();
      pose.position = Vector3(2 * (i % 16), 2 * (i / 16), .49);
      motion_t motion;
      motion.linear = Vector3(.1 * (i % 3 - 1), .07, -.04);
      motion.angular = Vector3(.3, -.2 * (i % 2), .4);
      bodies.emplace_back(body_instance_config_t{
          b.id(), b.modelPtr(), pose, motion, b.mobility()});
    }
    cuda_simulation_problem_t p;
    p.scene = std::make_shared<SceneSnapshot>(
        scene_snapshot_config_t{FrameId{1}, std::move(bodies)});
    p.config.contact.model = simulation_contact_model_e::limit_surface_6d;
    p.phases = {{.dt = .002, .steps = 2}};
    parity(gpu, p, 5e-4);
    auto result = gpu.run(std::span(&p, 1))[0];
    require(result.contacts.size() == std::size_t(count));
  }
}
void run() {
  check_simulation_math();
  projection_contact_strides();
  compound_instances();
  rolling_ball_6d();
  separated_pair_and_failure_diagnostic();
  large_mixed_batch();
  auto cap = cuda_capacity_t::small(5);
  cap.pairs = 64;
  CudaSimulator gpu(cap);
  cuda_simulation_problem_t p;
  p.scene = scene(1, 10, true, false);
  p.phases = {{.dt = .002, .steps = 100}};
  p.config.damping = .2;
  parity(gpu, p);
  // Non-axis-aligned frames and angular motion exercise offset-COM dynamics.
  auto free_body = p.scene->body(0);
  p.scene = std::make_shared<SceneSnapshot>(scene_snapshot_config_t{
      FrameId{1},
      {BodyInstance(body_instance_config_t{
          free_body.id(),
          free_body.modelPtr(),
          {Vector3(0, 0, 10),
           Quaternion(Eigen::AngleAxisd(.7, Vector3(1, 2, 3).normalized()))},
          {Vector3(.1, -.2, .3), Vector3(.4, -.2, .1)},
          mobility_e::dynamic})}});
  parity(gpu, p);
  // Independent rates must preserve CPU/GPU parity with an offset COM and
  // rotated body/inertial frames, including either zero component.
  for (auto const rates : {Vector3(.5, 1., 0.), Vector3(0., 1., 0.), Vector3(.5, 0., 0.)}) {
    p.config.linear_damping = rates.x();
    p.config.angular_damping = rates.y();
    parity(gpu, p);
  }
  // One unconstrained step has analytic decay at the COM, not the body origin.
  p.config.gravity.setZero();
  p.phases = {{.dt = .01, .steps = 1}};
  p.config.linear_damping = .5;
  p.config.angular_damping = 1.;
  auto const& initial = p.scene->body(0);
  auto const R = initial.frameFromBody().orientation.toRotationMatrix();
  auto const r = initial.model().inertial().body_from_inertial.position;
  Vector3 const w = initial.motion().angular / 1.01;
  Vector3 const v_com = (initial.motion().linear + R * initial.motion().angular.cross(r)) / 1.005;
  Vector3 const v_origin = v_com - R * w.cross(r);
  auto const independent = gpu.run(std::span(&p, 1))[0];
  require(independent.snapshot != nullptr);
  auto const& motion = independent.snapshot->body(0).motion();
  require(motion.linear.isApprox(v_origin, 1e-5));
  require(motion.angular.isApprox(w, 1e-5));
  p.config = {};
  p.scene = scene();
  p.phases = {{.dt = .002, .steps = 1}};
  parity(gpu, p);
  p.phases[0].steps = 80;
  parity(gpu, p, 8e-4);
  p.scene = scene(2);
  p.phases[0].steps = 20;
  parity(gpu, p, 2e-3);
  // DSF construction recenters nodes into a local geometry frame. Broad
  // phase must transform those bounds by frame_from_geometry, not body pose.
  auto ground_body = scene()->body(0);
  p.scene = std::make_shared<SceneSnapshot>(scene_snapshot_config_t{
      FrameId{1},
      {ground_body,
       BodyInstance(
           body_instance_config_t{EntityId{2},
                                  stone(false, false, Vector3(0, 0, -3)),
                                  {Vector3(0, 0, 3.49), Quaternion::Identity()},
                                  {},
                                  mobility_e::dynamic}),
       BodyInstance(body_instance_config_t{
           EntityId{3},
           stone(false, false, Vector3(2, 0, -3)),
           {Vector3(-2, 0, 4.48), Quaternion::Identity()},
           {},
           mobility_e::dynamic})}});
  p.phases[0].steps = 1;
  parity(gpu, p, 2e-3);
  // Pair orientation must not depend on the plane's body index.
  std::vector<BodyInstance> reversed;
  for (std::size_t n = p.scene->bodyCount(); n > 0; --n)
    reversed.push_back(p.scene->body(n - 1));
  p.scene = std::make_shared<SceneSnapshot>(
      scene_snapshot_config_t{FrameId{1}, std::move(reversed)});
  parity(gpu, p, 2e-3);
  p.scene = scene(1, .5);
  p.phases = {{.dt = .002, .steps = 0}};
  parity(gpu, p);
  // 4D torsional friction, with both plane/DSF and DSF/DSF patches.
  p.config.contact.model = simulation_contact_model_e::limit_surface_4d;
  std::vector<BodyInstance> spinning;
  auto base = scene(2, .49, false, true, true);
  for (std::size_t n = 0; n < base->bodyCount(); ++n) {
    auto const &b = base->body(n);
    auto motion = b.motion();
    if (b.isDynamic()) {
      motion.linear.x() = .02;
      motion.angular.z() = .3;
    }
    spinning.emplace_back(body_instance_config_t{
        b.id(), b.modelPtr(), b.frameFromBody(), motion, b.mobility()});
  }
  p.scene = std::make_shared<SceneSnapshot>(
      scene_snapshot_config_t{FrameId{1}, std::move(spinning)});
  p.phases = {{.dt = .002, .steps = 1}};
  parity(gpu, p, 4e-4);
  p.phases[0].steps = 30;
  parity(gpu, p, 3e-3);
  auto whole = gpu.run(std::span(&p, 1))[0];
  p.phases = {{.dt = .002, .steps = 10},
              {.dt = .002, .steps = 20, .continue_previous = true}};
  auto continued = gpu.run(std::span(&p, 1))[0];
  close(*whole.snapshot, *continued.snapshot, 1e-9);
  require(whole.phases[0].motion_integrals ==
          continued.phases[1].motion_integrals);
  require(whole.phases[0].solver.iters == continued.phases[1].solver.iters);
  auto invalid = p;
  invalid.phases[1].energy_threshold = 1;
  bool rejected = false;
  try {
    (void)gpu.run(std::span(&invalid, 1));
  } catch (std::invalid_argument const &) {
    rejected = true;
  }
  require(rejected);
  p.phases = {{.dt = .002, .steps = 400}};
  parity(gpu, p, 3e-3);
  // 6D adds tipping moments bounded by the same plane/DSF and DSF/DSF patches.
  p.config.contact.model = simulation_contact_model_e::limit_surface_6d;
  p.phases = {{.dt = .002, .steps = 1}};
  parity(gpu, p, 4e-4);
  p.phases[0].steps = 30;
  parity(gpu, p, 3e-3);
  p.phases[0].steps = 400;
  parity(gpu, p, 3e-3);
  p.config = {};
  p.scene = scene(1, .5);
  // Independent scenes may have different phase lengths; early completion
  // retains final contacts/stats while other scenes continue.
  p.phases = {{.dt = .002, .steps = 30, .sample_stride = 7}};
  auto short_job = p;
  short_job.request_id = 1;
  short_job.phases[0].steps = 1;
  auto quiet = p;
  quiet.request_id = 2;
  quiet.phases[0].quiet_steps = 3;
  quiet.phases[0].energy_threshold = 1;
  auto four = p;
  four.request_id = 3;
  four.config.contact.model = simulation_contact_model_e::limit_surface_4d;
  auto six = p;
  six.request_id = 4;
  six.config.contact.model = simulation_contact_model_e::limit_surface_6d;
  std::vector<cuda_simulation_problem_t> mixed{p, short_job, quiet, four, six};
  auto out = gpu.run(mixed);
  require(out[0].phases[0].steps == 30 && out[0].samples.size() == 5);
  require(out[1].phases[0].steps == 1 && out[1].samples.size() == 1 &&
          !out[1].contacts.empty());
  require(out[2].status == cuda_simulation_status_e::quiet &&
          out[2].phases[0].steps == 3 && out[2].samples.size() == 1);
  for (std::size_t j = 0; j < mixed.size(); ++j) {
    auto one = gpu.run(std::span(&mixed[j], 1))[0];
    close(*one.snapshot, *out[j].snapshot, 1e-9);
  }
  require(out[0].samples.back().step == 30);
  close(*out[0].samples.back().snapshot(), *out[0].snapshot, 1e-9);
  // Kinematic plane motion contributes to the constraint error and advances
  // its pose, while static bodies retain their incoming motion metadata.
  auto original = scene();
  std::vector<BodyInstance> moving;
  for (std::size_t n = 0; n < original->bodyCount(); ++n) {
    auto const &b = original->body(n);
    motion_t motion = b.motion();
    if (n == 0)
      motion.linear.z() = .03;
    moving.emplace_back(
        body_instance_config_t{b.id(), b.modelPtr(), b.frameFromBody(), motion,
                               n == 0 ? mobility_e::kinematic : b.mobility()});
  }
  p.scene = std::make_shared<SceneSnapshot>(
      scene_snapshot_config_t{FrameId{1}, std::move(moving)});
  p.phases = {{.dt = .002, .steps = 20}};
  parity(gpu, p, 1e-3);
  // A second phase changes roles and explicitly resets velocity.
  p.scene = scene(1, 10);
  p.phases = {{.dt = .01, .steps = 3},
              {.dt = .01,
               .steps = 0,
               .mobility = {{EntityId{2}, mobility_e::static_body}},
               .reset_motion = true}};
  auto phases = gpu.run(std::span(&p, 1))[0];
  require(phases.phases.size() == 2 &&
          phases.snapshot->body(EntityId{2}).mobility() ==
              mobility_e::static_body);
  require(phases.snapshot->body(EntityId{2}).motion().linear.isZero());
  // Stop runaway motion without running subsequent phases.
  p.phases = {{.dt = .01, .steps = 100, .motion_limit = .001},
              {.dt = .01, .steps = 5}};
  auto stopped = gpu.run(std::span(&p, 1))[0];
  require(stopped.status == cuda_simulation_status_e::motion_limit &&
          stopped.phases.size() == 1);
  cap.contacts = 1;
  CudaSimulator limited(cap);
  p.scene = scene(2);
  p.phases = {{.dt = .01, .steps = 1}};
  auto failure = limited.run(std::span(&p, 1))[0];
  require(failure.status == cuda_simulation_status_e::capacity_overflow &&
          !failure.snapshot && failure.job.capacity == 1);
  auto valid = p;
  valid.request_id = 1;
  valid.scene = scene(1, 10, false, false);
  auto isolated = limited.run(std::vector{p, valid});
  require(!isolated[0].snapshot && isolated[1].snapshot &&
          isolated[1].status == cuda_simulation_status_e::complete);
  auto single = limited.run(std::span(&valid, 1))[0];
  close(*isolated[1].snapshot, *single.snapshot, 1e-9);
  require(gpu.run({}).empty());
}
} // namespace
int main() {
  if (cuda_devices().empty())
    return 77;
  try {
    {
      cuda_simulation_problem_t p;
      p.scene = scene(1, 10, true, false);
      p.config.gravity.setZero();
      cuda_simulation_phase_t phase;
      phase.dt = .01; phase.steps = 20;
      phase.external_forces[EntityId{2}] = Vector3(2, 1, -.5);
      phase.external_force_steps = 10;
      p.phases = {phase};
      CudaSimulator gpu(cuda_capacity_t::small(1));
      auto out = gpu.run(std::span(&p, 1))[0];
      require(out.snapshot != nullptr);
      Simulator cpu(p.config);
      auto ref = p.scene;
      for (int n = 0; n < 20; ++n)
        ref = cpu.step(*ref, .01, n < 10 ? phase.external_forces : std::map<EntityId, Vector3>{}).snapshot;
      close(*out.snapshot, *ref, 1e-5);
      require(out.snapshot->body(EntityId{2}).motion().angular.norm() < 1e-5);
    }
    run();
    std::cout << "CUDA scene simulation checks passed\n";
  } catch (std::exception const &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
