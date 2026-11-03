#include <stacking_core/posegen.hpp>

#include "../../src/posegen/objective.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <source_location>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace stacking_core;

void require(
  bool condition,
  std::source_location location = std::source_location::current()) {
  if (!condition) {
    throw std::runtime_error(
      "posegen test requirement failed at line " +
      std::to_string(location.line()));
  }
}

Scalar equilibrium_cost(posegen_result_t const& result) {
  Scalar value = 0.0;
  for (auto const& [id, wrench] : result.net_wrench) {
    static_cast<void>(id);
    value += 0.5 * wrench.squaredNorm();
  }
  return value;
}

Matrix3X cube_nodes(Vector3 const& center, Vector3 const& half_extent) {
  Matrix3X nodes(3, 8);
  int col = 0;
  for (Scalar x : {-half_extent.x(), half_extent.x()}) {
    for (Scalar y : {-half_extent.y(), half_extent.y()}) {
      for (Scalar z : {-half_extent.z(), half_extent.z()}) {
        nodes.col(col++) = center + Vector3 {x, y, z};
      }
    }
  }
  return nodes;
}

std::shared_ptr<BodyModel const> make_model(
  std::uint64_t model_id,
  std::vector<Matrix3X> nodes, Scalar mass = 1.0) {
  std::vector<geometry_config_t> geometries;
  std::uint64_t geometry_id = 1;
  for (Matrix3X& geometry_nodes : nodes) {
    geometries.push_back(dsf_vert_geometry_config_t {
      .properties = geometry_properties_t {
        .id = GeometryId {geometry_id++},
        .body_from_geometry = pose_t {},
        .material = material_t {.friction = 0.6},
      },
      .nodes = std::move(geometry_nodes),
      .sharpness = 70,
    });
  }
  return std::make_shared<BodyModel>(body_model_config_t {
    .id = BodyModelId {model_id},
    .inertial = inertial_t {
      .body_from_inertial = pose_t {},
      .mass = mass,
      .inertia = Matrix3::Identity(),
    },
    .geometries = std::move(geometries),
  });
}

BodyInstance make_body(
  std::uint64_t id,
  std::shared_ptr<BodyModel const> model,
  Vector3 const& position) {
  return BodyInstance(body_instance_config_t {
    .id = EntityId {id},
    .model = std::move(model),
    .frame_from_body = pose_t {position, Quaternion::Identity()},
    .motion = motion_t {},
    .mobility = mobility_e::dynamic,
  });
}

struct scene_t {
  std::shared_ptr<SceneSnapshot const> snapshot;
  SceneView view;
};

scene_t make_scene(std::vector<BodyInstance> bodies) {
  std::vector<EntityId> ids;
  ids.reserve(bodies.size());
  for (BodyInstance const& body : bodies) {
    ids.push_back(body.id());
  }
  auto snapshot = std::make_shared<SceneSnapshot>(scene_snapshot_config_t {
    .frame = FrameId {1},
    .bodies = std::move(bodies),
  });
  SceneView view {snapshot, std::move(ids)};
  return scene_t {std::move(snapshot), std::move(view)};
}

void require_pose_near(
  pose_t const& actual,
  Vector3 const& expected_position,
  Quaternion const& expected_orientation,
  Scalar tol) {
  require((actual.position - expected_position).norm() < tol);
  require(actual.orientation.angularDistance(expected_orientation) < tol);
}

void require_solver_stats(
  posegen_result_t const& result,
  posegen_config_t const& config) {
  posegen_solver_stats_t const& solver = result.solver;
  require(solver.iters >= 0);
  require(solver.iters <= config.trust_region.max_iters);
  require(solver.accepted_iters <= solver.iters);
  require(solver.objective_evals == solver.iters + 1);
  require(
    solver.scene_graph_rebuilds + solver.scene_graph_reuses ==
    solver.objective_evals);
  require(std::isfinite(solver.grad_norm));
  require(std::isfinite(solver.trust_region_radius));
  // The augmented Lagrangian counts trust-region steps, which are zero when
  // the warm start already meets the tolerance.
  require(
    solver.force_solver.iters > 0 ||
    config.force_solver.method ==
      posegen_force_solver_e::augmented_lagrangian);
  require(solver.force_solver.iters <= config.force_solver.max_iters);
  require(std::isfinite(solver.force_solver.primal_residual));
  require(std::isfinite(solver.force_solver.dual_residual));
}

// The reference values below were produced by diffsim, so every field where
// stacking-core's default has since moved is pinned back to diffsim's value
// here rather than relying on the two happening to agree. stacking-core's
// defaults follow its consumers and its own measurements, and may move again.
posegen_config_t diffsim_reference_config() {
  posegen_config_t config;
  config.objective.eps_target = 5e-1;
  config.objective.k_potential = 1.0;
  config.force_solver.tol_abs = 1e-3;
  config.force_solver.tol_rel = 1e-4;
  return config;
}

}  // namespace

// The pose update of the trust-region solver: translate, then rotate by the
// body-frame rotation vector.
pose_t step_pose(pose_t const& pose, Vector6 const& step) {
  Scalar const angle = step.tail<3>().norm();
  Quaternion rotation = Quaternion::Identity();
  if (angle > 0.0) {
    rotation = Quaternion {
      Eigen::AngleAxis<Scalar> {angle, step.tail<3>() / angle}};
  }
  return pose_t {pose.position + step.head<3>(), pose.orientation * rotation};
}

Vector6 finite_difference_grad(
  posegen_detail::PoseObjective& objective, pose_t const& pose, Scalar h) {
  Vector6 grad;
  for (int i = 0; i < 6; ++i) {
    Vector6 step = Vector6::Zero();
    step[i] = h;
    grad[i] = (objective.eval(step_pose(pose, step)).objective -
               objective.eval(step_pose(pose, -step)).objective) / (2.0 * h);
  }
  return grad;
}

// Exact force solves, so the pose gradient can be compared with finite
// differences of the objective.
posegen_config_t exact_force_config() {
  posegen_config_t config;
  config.force_solver.method = posegen_force_solver_e::augmented_lagrangian;
  config.force_solver.tol_abs = 1e-11;
  config.force_solver.tol_rel = 1e-12;
  config.force_solver.max_iters = 100000;
  return config;
}

int main() {
  using namespace stacking_core;

  auto const cube = make_model(1, {
    cube_nodes(Vector3::Zero(), Vector3::Constant(0.5)),
  });
  auto const target = make_model(2, {
    cube_nodes(
      Vector3 {0.0, 0.0, 0.75}, Vector3 {0.8, 0.8, 0.75}),
  });
  auto const two_cube = make_model(3, {
    cube_nodes(
      Vector3 {-0.3, 0.0, 0.0}, Vector3 {0.25, 0.25, 0.5}),
    cube_nodes(
      Vector3 {0.3, 0.0, 0.0}, Vector3 {0.25, 0.25, 0.5}),
  });

  PoseGenerator generator {diffsim_reference_config()};
  posegen_config_t const config = generator.config();

  scene_t ground_scene = make_scene({
    make_body(1, cube, Vector3 {0.0, 0.0, 1.5}),
  });
  posegen_problem_t const ground_problem {
    .scene = ground_scene.view,
    .candidate = EntityId {1},
    .targets = {},
    .boundaries = {},
  };
  posegen_result_t const ground = generator.solve(ground_problem);
  require(is_valid(ground.optimal_pose));
  // Emitted by diffsim's DSF posegen for the identical cube and defaults.
  require_pose_near(
    ground.optimal_pose,
    Vector3 {0.0, 0.0, 0.40737580471059948},
    Quaternion::Identity(),
    2e-12);
  require(std::abs(equilibrium_cost(ground) - 0.0047708433048919497) < 2e-12);
  require(std::abs(ground.c_gap - 0.10262500000000002) < 2e-12);
  require(ground.candidate_contact_forces.cols() == 1);
  require(ground.net_wrench.contains(EntityId {1}));
  require(ground.solver.scene_graph_rebuilds == 1);
  require_solver_stats(ground, config);

  // k_xy anchors the initial XY with a matching gradient and Hessian.
  {
    posegen_config_t anchored = config;
    anchored.objective.k_xy = 2.0;
    posegen_detail::PoseObjective plain(config, ground_problem);
    posegen_detail::PoseObjective xy(anchored, ground_problem);
    auto pose = ground_scene.view.body(EntityId {1}).frameFromBody();
    pose.position += Vector3 {0.1, -0.2, 0.05};
    auto const a = plain.eval(pose);
    auto const b = xy.eval(pose);
    Vector6 grad = Vector6::Zero();
    grad.head<2>() << 0.2, -0.4;
    Matrix6 hess = Matrix6::Zero();
    hess(0, 0) = hess(1, 1) = 2.0;
    require(std::abs(b.objective - a.objective - 0.05) < 1e-12);
    require((b.grad - a.grad - grad).norm() < 1e-12);
    require((b.hess - a.hess - hess).norm() < 1e-12);
  }

  // Height is a geometric preference, even when candidate/scene masses differ.
  // Isolate its contribution from force costs at the same contact geometry.
  for (Scalar candidate_mass : {1.0, 9.0}) {
    auto const weighted_candidate = make_model(101, {
      cube_nodes(Vector3::Zero(), Vector3 {0.5, 0.5, 0.5}),
    }, candidate_mass);
    auto const weighted_support = make_model(102, {
      cube_nodes(Vector3::Zero(), Vector3 {0.5, 0.5, 0.5}),
    }, 10.0 - candidate_mass);
    scene_t const weighted_scene = make_scene({
      make_body(1, weighted_candidate, Vector3 {0.0, 0.0, 1.4}),
      make_body(2, weighted_support, Vector3 {0.0, 0.0, 0.5}),
    });
    posegen_problem_t const weighted_problem {
      .scene = weighted_scene.view, .candidate = EntityId {1},
      .targets = {}, .boundaries = {},
    };
    posegen_config_t without_height = config;
    without_height.objective.k_potential = 0.0;
    posegen_config_t with_height = without_height;
    with_height.objective.k_potential = 0.13;
    posegen_detail::PoseObjective base(without_height, weighted_problem);
    posegen_detail::PoseObjective height(with_height, weighted_problem);
    auto const pose = weighted_scene.view.body(EntityId {1}).frameFromBody();
    auto const a = base.eval(pose);
    auto const b = height.eval(pose);
    Scalar const slope = 0.13 * config.objective.gravity;
    require(std::abs(b.objective - a.objective - slope * pose.position.z()) < 1e-10);
    Vector6 expected = Vector6::Zero();
    expected[2] = slope;
    require((b.grad - a.grad - expected).norm() < 1e-10);
  }

  // Profiling is observational, includes rejected trials, and resets each call.
  PoseGenerator profiled_generator {config};
  posegen_profile_t profile;
  auto const profiled = profiled_generator.solve(ground_problem, &profile);
  require_pose_near(profiled.optimal_pose, ground.optimal_pose.position,
                    ground.optimal_pose.orientation, 1e-14);
  require(equilibrium_cost(profiled) == equilibrium_cost(ground));
  require(profiled.c_gap == ground.c_gap);
  require(!profile.scene_reused);
  require(profile.bodies == 1);
  require(profile.geometries_per_body == std::vector<std::size_t> {1});
  require(profile.nodes_per_dsf == std::vector<std::size_t> {8});
  require(profile.evaluations.size() ==
          static_cast<std::size_t>(profiled.solver.objective_evals));
  int accepted = 0;
  double evaluation_seconds = 0.0;
  for (auto const& evaluation : profile.evaluations) {
    accepted += evaluation.accepted;
    require(evaluation.ground_contacts == 1);
    require(evaluation.pair_contacts == 0);
    require(evaluation.incidences == 1);
    require(evaluation.max_body_degree == 1);
    require(evaluation.force_solver.iters > 0);
    require(evaluation.force_seconds >= 0.0);
    require(evaluation.evaluation_seconds >= evaluation.collision_seconds +
            evaluation.graph_seconds + evaluation.force_seconds);
    evaluation_seconds += evaluation.evaluation_seconds;
  }
  require(accepted == profiled.solver.accepted_iters + 1);
  require(profile.solve_seconds >= profile.setup_seconds + evaluation_seconds);
  auto const repeated = profiled_generator.solve(ground_problem, &profile);
  require(profile.scene_reused);
  require(profile.geometries_per_body.size() == 1);
  require(profile.evaluations.size() ==
          static_cast<std::size_t>(repeated.solver.objective_evals));

  scene_t continued_ground_scene = make_scene({
    make_body(1, cube, ground.optimal_pose.position),
  });
  posegen_result_t const continued_ground = generator.solve(
    posegen_problem_t {
      .scene = continued_ground_scene.view,
      .candidate = EntityId {1},
      .targets = {},
      .boundaries = {},
    });
  require(continued_ground.solver.scene_graph_rebuilds == 0);
  require(
    continued_ground.solver.scene_graph_reuses ==
    continued_ground.solver.objective_evals);
  require_solver_stats(continued_ground, config);

  scene_t stack_scene = make_scene({
    make_body(1, cube, Vector3 {0.1, 0.0, 1.4}),
    make_body(2, cube, Vector3 {0.0, 0.0, 0.5}),
  });
  posegen_result_t const stack = generator.solve(posegen_problem_t {
    .scene = stack_scene.view,
    .candidate = EntityId {1},
    .targets = {},
    .boundaries = {},
  });
  // The stack, multi, and boundary values are no longer diffsim's. The pose
  // objective now includes the force solve's rho regularization, so its value
  // is the minimum whose envelope gradient the pose update uses, and the cone
  // KKT multiplier sums the shared rho from both contact copies, and the
  // cone term differentiates the world-frame cone, sign and friction included
  // (checked against finite differences on the slope below). With
  // that gradient the candidate slides off the lower cube, as it already did
  // with exact force solves; only diffsim's force error kept it on top.
  require_pose_near(
    stack.optimal_pose,
    Vector3 {1.1199413453981437, 7.378592174349525e-5, 0.40735842022175056},
    Quaternion {
      0.99999999663311478,
      1.9973853012446329e-8,
      6.4503839596739147e-7,
      8.2057017094157176e-5},
    5e-7);
  require(std::abs(equilibrium_cost(stack) - 0.0047152253357131604) < 1e-9);
  require(std::abs(stack.c_gap - 0.10264238451773561) < 1e-9);
  require_solver_stats(stack, config);

  // A placed body outside the candidate's contact component takes no part in
  // the force solve and is not reported as unbalanced.
  {
    scene_t apart_scene = make_scene({
      make_body(1, cube, Vector3 {0.0, 0.0, 1.52}),
      make_body(2, cube, Vector3 {0.0, 0.0, 0.5}),
      make_body(5, cube, Vector3 {3.0, 0.0, 0.5}),
    });
    posegen_problem_t const apart_problem {
      .scene = apart_scene.view,
      .candidate = EntityId {1},
    };
    posegen_detail::PoseObjective objective(config, apart_problem);
    auto const apart = objective.eval(
      apart_scene.view.body(EntityId {1}).frameFromBody());
    require(apart.net_wrench.contains(EntityId {1}));
    require(apart.net_wrench.contains(EntityId {2}));
    require(!apart.net_wrench.contains(EntityId {5}));
  }

  scene_t target_scene = make_scene({
    make_body(1, cube, Vector3 {1.2, 0.0, 1.3}),
    make_body(3, target, Vector3::Zero()),
  });
  posegen_result_t const target_result = generator.solve(posegen_problem_t {
    .scene = target_scene.view,
    .candidate = EntityId {1},
    .targets = {EntityId {3}},
    .boundaries = {},
  });
  require_pose_near(
    target_result.optimal_pose,
    Vector3 {
      0.83357780678175786,
      3.7833720132819969e-7,
      0.40745566664618427},
    Quaternion {
      0.99999999999999611,
      -1.3128509616297982e-11,
      8.7108734259999017e-8,
      -6.7547516551584151e-9},
    3e-6);
  require(std::abs(equilibrium_cost(target_result) - 0.0047169948256394357) < 1e-9);
  require(std::abs(target_result.c_gap - 0.10254513806494148) < 1e-8);
  require(target_result.optimal_pose.position.x() < 1.0);
  require_solver_stats(target_result, config);

  scene_t multi_scene = make_scene({
    make_body(1, two_cube, Vector3 {0.0, 0.0, 1.4}),
    make_body(2, cube, Vector3 {0.0, 0.0, 0.5}),
  });
  posegen_result_t const multi = generator.solve(posegen_problem_t {
    .scene = multi_scene.view,
    .candidate = EntityId {1},
    .targets = {},
    .boundaries = {},
  });
  require_pose_near(
    multi.optimal_pose,
    Vector3 {0.0, 0.0, 1.4776279677721378},
    Quaternion::Identity(),
    1e-8);
  require(std::abs(equilibrium_cost(multi) - 0.0059325147489877423) < 1e-10);
  require(std::abs(multi.c_gap - 0.082628386048901853) < 1e-9);
  require(multi.candidate_contact_forces.cols() == 2);
  require_solver_stats(multi, config);

  PoseGenerator multi_profiled {config};
  auto const multi_trace_result = multi_profiled.solve(posegen_problem_t {
    .scene = multi_scene.view,
    .candidate = EntityId {1},
  }, &profile);
  require_pose_near(multi_trace_result.optimal_pose, multi.optimal_pose.position,
                    multi.optimal_pose.orientation, 1e-14);
  require(profile.scene_ground_contacts == 1);
  auto const& initial_eval = profile.evaluations.front();
  require(initial_eval.pair_contacts == 2);
  require(initial_eval.ground_contacts == 3);
  require(initial_eval.incidences == 7);
  require(initial_eval.max_body_degree == 4);
  for (auto const& evaluation : profile.evaluations) {
    require(evaluation.incidences ==
            evaluation.ground_contacts + 2 * evaluation.pair_contacts);
    require(evaluation.body_degrees.size() == evaluation.force_nodes);
  }

  scene_t boundary_scene = make_scene({
    make_body(1, cube, Vector3 {0.1, 0.0, 1.4}),
    make_body(2, cube, Vector3 {0.0, 0.0, 0.5}),
  });
  posegen_result_t const boundary = generator.solve(posegen_problem_t {
    .scene = boundary_scene.view,
    .candidate = EntityId {1},
    .targets = {},
    .boundaries = {EntityId {2}},
  });
  // This locks both corrected cone KKT derivatives. The legacy diffsim result
  // is intentionally not the oracle because eval.cpp selected Eigen col(-1)
  // for the cone pose gradient, and divided the cone force gradient by a
  // magnitude built from one tangent and the normal instead of both tangents.
  // With rho shared between contact copies, this boundary-supported cube
  // stays on its support. The sliding slope below checks the active cone term.
  require_pose_near(
    boundary.optimal_pose,
    Vector3 {
      0.11336388830540624,
      -1.0636311576632286e-19,
      1.4182559022592425},
    Quaternion {
      0.99999984354715277,
      1.7610329747358914e-17,
      0.00055937971897293299,
      -1.7022455471228889e-20},
    2e-6);
  require(std::abs(equilibrium_cost(boundary) - 0.0012435554959111708) < 1e-9);
  require(std::abs(boundary.c_gap - 0.10160235242931613) < 1e-8);
  require_solver_stats(boundary, config);

  // The interior-point backend solves the same force subproblem directly over
  // one force per contact. It must reach the same pose as the graph solver.
  // The stack scene would not do: it ends on the ground, where the position
  // along the ground is nearly free and each backend stops somewhere else.
  scene_t admm_scene = make_scene({
    make_body(1, two_cube, Vector3 {0.0, 0.0, 1.4}),
    make_body(2, cube, Vector3 {0.0, 0.0, 0.5}),
  });
  scene_t interior_scene = make_scene({
    make_body(1, two_cube, Vector3 {0.0, 0.0, 1.4}),
    make_body(2, cube, Vector3 {0.0, 0.0, 0.5}),
  });
  posegen_config_t interior_config = diffsim_reference_config();
  interior_config.force_solver.method =
    posegen_force_solver_e::interior_point;
  require(
    posegen_config_t {}.force_solver.method ==
    posegen_force_solver_e::graph_admm);

  PoseGenerator admm_generator {diffsim_reference_config()};
  PoseGenerator interior_generator {interior_config};
  posegen_result_t const admm_result = admm_generator.solve(
    posegen_problem_t {
      .scene = admm_scene.view,
      .candidate = EntityId {1},
      .targets = {},
      .boundaries = {},
    });
  posegen_result_t const interior_result = interior_generator.solve(
    posegen_problem_t {
      .scene = interior_scene.view,
      .candidate = EntityId {1},
      .targets = {},
      .boundaries = {},
    });
  require(interior_result.solver.force_solver.converged);
  require(interior_result.solver.force_solver.iters > 0);
  require_pose_near(
    interior_result.optimal_pose,
    admm_result.optimal_pose.position,
    admm_result.optimal_pose.orientation,
    1e-4);
  require(
    std::abs(equilibrium_cost(interior_result) - equilibrium_cost(admm_result)) < 1e-4);
  require(interior_result.candidate_contact_forces.cols() ==
    admm_result.candidate_contact_forces.cols());
  require_solver_stats(interior_result, interior_config);

  // The augmented Lagrangian backend solves the same per-contact problem.
  // Its tolerance measures a different residual, so the backends are compared
  // at a tight tolerance, where both must reach the exact subproblem solution.
  posegen_config_t exact_interior_config = interior_config;
  exact_interior_config.force_solver.tol_abs = 1e-8;
  exact_interior_config.force_solver.tol_rel = 1e-9;
  posegen_config_t alm_config = exact_interior_config;
  alm_config.force_solver.method =
    posegen_force_solver_e::augmented_lagrangian;
  scene_t exact_interior_scene = make_scene({
    make_body(1, two_cube, Vector3 {0.0, 0.0, 1.4}),
    make_body(2, cube, Vector3 {0.0, 0.0, 0.5}),
  });
  scene_t alm_scene = make_scene({
    make_body(1, two_cube, Vector3 {0.0, 0.0, 1.4}),
    make_body(2, cube, Vector3 {0.0, 0.0, 0.5}),
  });
  PoseGenerator exact_interior_generator {exact_interior_config};
  PoseGenerator alm_generator {alm_config};
  posegen_result_t const exact_interior_result =
    exact_interior_generator.solve(posegen_problem_t {
      .scene = exact_interior_scene.view,
      .candidate = EntityId {1},
      .targets = {},
      .boundaries = {},
    });
  posegen_result_t const alm_result = alm_generator.solve(posegen_problem_t {
    .scene = alm_scene.view,
    .candidate = EntityId {1},
    .targets = {},
    .boundaries = {},
  });
  require(alm_result.solver.force_solver.converged);
  require_pose_near(
    alm_result.optimal_pose,
    exact_interior_result.optimal_pose.position,
    exact_interior_result.optimal_pose.orientation,
    1e-8);
  require(std::abs(equilibrium_cost(alm_result) - equilibrium_cost(exact_interior_result)) < 1e-10);
  require(alm_result.candidate_contact_forces.cols() == 2);
  require_solver_stats(alm_result, alm_config);

  // A candidate on a slope steeper than its friction angle loads its contact
  // at the friction limit, so the cone multiplier and the cone term of the
  // pose gradient are active; the stacked scenes above only exercise sticking
  // contacts, where that term vanishes.
  {
    Quaternion const tilt {
      Eigen::AngleAxis<Scalar> {0.7, Vector3::UnitY()}};
    Vector3 const normal = tilt * Vector3::UnitZ();
    pose_t const slope_pose {Vector3 {0.0, 0.0, 2.0}, tilt};
    pose_t const candidate_pose {
      slope_pose.position + 0.65 * normal + 0.2 * (tilt * Vector3::UnitX()) +
        Vector3 {0.0, 0.05, 0.0},
      tilt * Quaternion {Eigen::AngleAxis<Scalar> {0.03, Vector3::UnitX()}}};
    auto const slab = make_model(4, {
      cube_nodes(Vector3::Zero(), Vector3 {2.0, 1.0, 0.25}),
    });
    auto body = [](std::uint64_t id, std::shared_ptr<BodyModel const> model,
                   pose_t const& pose) {
      return BodyInstance(body_instance_config_t {
        .id = EntityId {id},
        .model = std::move(model),
        .frame_from_body = pose,
        .motion = motion_t {},
        .mobility = mobility_e::dynamic,
      });
    };
    scene_t slope_scene = make_scene({
      body(1, cube, candidate_pose),
      body(2, slab, slope_pose),
    });
    posegen_config_t const exact = exact_force_config();
    posegen_detail::PoseObjective objective(exact, posegen_problem_t {
      .scene = slope_scene.view,
      .candidate = EntityId {1},
      .targets = {},
      .boundaries = {EntityId {2}},
    });
    Vector6 const grad = objective.eval(candidate_pose).grad;
    Scalar multiplier = 0.0;
    for (auto const& [entities, edge] : objective.force_graph()
           .edges<posegen_detail::force_factor_e::pair_contact>()) {
      static_cast<void>(entities);
      multiplier = std::max(multiplier, edge.contact_multiplier);
    }
    require(multiplier > 1e-2);
    Vector6 const fd = finite_difference_grad(objective, candidate_pose, 1e-6);
    require((grad - fd).norm() < 1e-5 * fd.norm());
  }

  // Robust load cases: each horizontal push on the candidate is balanced by
  // its own contact forces, through the supporting cube down to the ground.
  // Their weighted cost enters the objective, and its pose gradient must match
  // finite differences.
  {
    pose_t const candidate_pose {
      Vector3 {0.12, 0.05, 1.45},
      Quaternion {Eigen::AngleAxis<Scalar> {0.04, Vector3 {1.0, 2.0, 0.0}.normalized()}}};
    scene_t robust_scene = make_scene({
      make_body(1, cube, candidate_pose.position),
      make_body(2, cube, Vector3 {0.0, 0.0, 0.5}),
    });
    posegen_problem_t const robust_problem {
      .scene = robust_scene.view,
      .candidate = EntityId {1},
      .targets = {},
      .boundaries = {},
    };
    posegen_config_t const exact = exact_force_config();
    posegen_config_t robust = exact;
    robust.objective.k_robust = 0.5;
    robust.objective.robust_load = 0.2;
    posegen_detail::PoseObjective nominal_objective(exact, robust_problem);
    posegen_detail::PoseObjective robust_objective(robust, robust_problem);
    auto const nominal_eval = nominal_objective.eval(candidate_pose);
    auto const robust_eval = robust_objective.eval(candidate_pose);
    require(nominal_eval.c_feq_robust == 0.0);
    require(robust_eval.c_feq_robust > nominal_eval.c_feq);
    require(robust_eval.objective > nominal_eval.objective);
    // The nominal terms and the reported nominal solution are unchanged.
    require(std::abs(robust_eval.c_feq - nominal_eval.c_feq) < 1e-12);
    // The nominal gradient itself carries a ~1e-5 relative residual on this
    // scene, so the cases are checked not to add error of their own.
    Vector6 const nominal_fd =
      finite_difference_grad(nominal_objective, candidate_pose, 1e-6);
    Vector6 const robust_fd =
      finite_difference_grad(robust_objective, candidate_pose, 1e-6);
    Scalar const nominal_error =
      (nominal_eval.grad - nominal_fd).norm() / nominal_fd.norm();
    Scalar const robust_error =
      (robust_eval.grad - robust_fd).norm() / robust_fd.norm();
    require(nominal_error < 1e-4);
    require(robust_error < 1.5 * nominal_error + 1e-7);
  }

  bool rejected_candidate = false;
  try {
    (void)generator.solve(posegen_problem_t {
      .scene = ground_scene.view,
      .candidate = EntityId {2},
      .targets = {},
      .boundaries = {},
    });
  } catch (std::invalid_argument const&) {
    rejected_candidate = true;
  }
  require(rejected_candidate);

  bool rejected_roles = false;
  try {
    (void)generator.solve(posegen_problem_t {
      .scene = target_scene.view,
      .candidate = EntityId {1},
      .targets = {EntityId {3}},
      .boundaries = {EntityId {3}},
    });
  } catch (std::invalid_argument const&) {
    rejected_roles = true;
  }
  require(rejected_roles);

  posegen_config_t invalid = generator.config();
  invalid.force_solver.max_iters = 0;
  bool rejected_config = false;
  try {
    generator.setConfig(invalid);
  } catch (std::invalid_argument const&) {
    rejected_config = true;
  }
  require(rejected_config);
}
