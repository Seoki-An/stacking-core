#include <stacking_core/simulation.hpp>

#include <memory>
#include <cmath>
#include <limits>
#include <source_location>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void require(
  bool condition,
  std::source_location location = std::source_location::current()) {
  if (!condition) {
    throw std::runtime_error(
      "simulation test requirement failed at line " +
      std::to_string(location.line()));
  }
}

stacking_core::Matrix3X octahedron(stacking_core::Scalar radius) {
  using namespace stacking_core;
  Matrix3X nodes(3, 6);
  nodes.col(0) = radius * Vector3::UnitX();
  nodes.col(1) = -radius * Vector3::UnitX();
  nodes.col(2) = radius * Vector3::UnitY();
  nodes.col(3) = -radius * Vector3::UnitY();
  nodes.col(4) = radius * Vector3::UnitZ();
  nodes.col(5) = -radius * Vector3::UnitZ();
  return nodes;
}

std::shared_ptr<stacking_core::BodyModel const> penetrating_model() {
  using namespace stacking_core;
  std::vector<geometry_config_t> geometries;
  geometries.push_back(dsf_vert_geometry_config_t {
    .properties = geometry_properties_t {
      .id = GeometryId {4},
      .body_from_geometry = pose_t {},
      .material = material_t {.friction = 0.6},
    },
    .nodes = octahedron(0.5),
    .sharpness = 20,
  });
  return std::make_shared<BodyModel>(body_model_config_t {
    .id = BodyModelId {4},
    .inertial = inertial_t {
      .body_from_inertial = pose_t {},
      .mass = 2.0,
      .inertia = Vector3 {0.4, 0.6, 0.8}.asDiagonal(),
    },
    .geometries = std::move(geometries),
  });
}

std::shared_ptr<stacking_core::BodyModel const> ground_model() {
  using namespace stacking_core;
  std::vector<geometry_config_t> geometries;
  geometries.push_back(plane_geometry_config_t {
    .properties = geometry_properties_t {
      .id = GeometryId {5},
      .body_from_geometry = pose_t {},
      .material = material_t {.friction = 0.6},
    },
  });
  return std::make_shared<BodyModel>(body_model_config_t {
    .id = BodyModelId {5},
    .inertial = std::nullopt,
    .geometries = std::move(geometries),
  });
}

// A body penetrating the ground by 10 mm, at rest.
stacking_core::SceneSnapshot penetrating_scene() {
  using namespace stacking_core;
  std::vector<BodyInstance> bodies;
  bodies.emplace_back(body_instance_config_t {
    .id = EntityId {10},
    .model = ground_model(),
    .frame_from_body = pose_t {},
    .motion = motion_t {},
    .mobility = mobility_e::static_body,
  });
  bodies.emplace_back(body_instance_config_t {
    .id = EntityId {11},
    .model = penetrating_model(),
    .frame_from_body = pose_t {
      Vector3 {0.0, 0.0, 0.49}, Quaternion::Identity()},
    .motion = motion_t {},
    .mobility = mobility_e::dynamic,
  });
  return SceneSnapshot {scene_snapshot_config_t {
    .frame = FrameId {1},
    .bodies = std::move(bodies),
  }};
}

stacking_core::Scalar separation_speed(
  stacking_core::simulation_config_t config) {
  using namespace stacking_core;
  Simulator simulator {std::move(config)};
  SceneSnapshot const scene = penetrating_scene();
  simulation_result_t const result = simulator.step(scene, 0.01);
  return result.snapshot->body(EntityId {11}).motion().linear.z();
}

std::shared_ptr<stacking_core::BodyModel const> model_without_inertial() {
  using namespace stacking_core;
  std::vector<geometry_config_t> geometries;
  geometries.push_back(point_geometry_config_t {
    .properties = geometry_properties_t {
      .id = GeometryId {1},
      .body_from_geometry = pose_t {},
      .material = material_t {},
    },
  });
  return std::make_shared<BodyModel>(body_model_config_t {
    .id = BodyModelId {1},
    .inertial = std::nullopt,
    .geometries = std::move(geometries),
  });
}

void test_damping() {
  using namespace stacking_core;
  auto const model = penetrating_model();
  SceneSnapshot const scene {scene_snapshot_config_t {
    .frame = FrameId {1},
    .bodies = {BodyInstance {body_instance_config_t {
      .id = EntityId {11},
      .model = model,
      .frame_from_body = pose_t {},
      .motion = motion_t {
        .linear = Vector3::UnitX(), .angular = Vector3::UnitZ()},
      .mobility = mobility_e::dynamic,
    }}},
  }};
  for (Scalar const damping : {0.0, 0.001, 0.5, 100.0}) {
    for (Scalar const dt : {0.01, 0.02}) {
      simulation_config_t config;
      config.gravity.setZero();
      config.damping = damping;
      Simulator simulator {config};
      int const steps = static_cast<int>(1.0 / dt);
      auto const result = simulator.step_n(scene, dt, steps);
      auto const& body = result.snapshot->body(EntityId {11});
      // Translation and rotation decay equally despite different mass/inertia.
      Scalar const decay = std::pow(1.0 + damping * dt, -steps);
      require(body.motion().linear.isApprox(decay * Vector3::UnitX(), 1e-10));
      require(body.motion().angular.isApprox(decay * Vector3::UnitZ(), 1e-10));
      // Physical mass/inertia are not inflated by the implicit solve matrix.
      require(body.modelPtr() == model);
      auto const& inertia = body.model().inertial();
      Scalar const energy = 0.5 * inertia.mass * body.motion().linear.squaredNorm()
        + 0.5 * body.motion().angular.dot(inertia.inertia * body.motion().angular);
      Scalar const expected_energy = 1.4 * decay * decay;
      require(std::abs(energy - expected_energy) < 1e-10);
      if (damping == 0.5) {
        require(std::abs(decay - std::exp(-damping)) < 0.002);
      }
    }
  }
  // Independent rates: changing one component must not damp the other.
  for (auto const rates : {Vector3(.5, 0., 0.), Vector3(0., 1., 0.), Vector3(.5, 1., 0.)}) {
    simulation_config_t config;
    config.gravity.setZero();
    config.damping = 10.;  // Explicit components override the shared fallback.
    config.linear_damping = rates.x();
    config.angular_damping = rates.y();
    auto const result = Simulator(config).step_n(scene, .01, 100);
    auto const& motion = result.snapshot->body(EntityId {11}).motion();
    require(motion.linear.isApprox(std::pow(1. + .01 * rates.x(), -100) * Vector3::UnitX(), 1e-10));
    require(motion.angular.isApprox(std::pow(1. + .01 * rates.y(), -100) * Vector3::UnitZ(), 1e-10));
  }
  for (bool const angular : {false, true}) {
    for (Scalar const invalid : {-1., std::numeric_limits<Scalar>::infinity(),
                                  std::numeric_limits<Scalar>::quiet_NaN()}) {
      simulation_config_t config;
      (angular ? config.angular_damping : config.linear_damping) = invalid;
      bool rejected = false;
      try { (void)Simulator(config); }
      catch (std::invalid_argument const&) { rejected = true; }
      require(rejected);
    }
  }
  // Gravity enters the RHS; pose integration uses the newly solved velocity.
  simulation_config_t gravity_config;
  gravity_config.damping = 0.5;
  Simulator gravity_simulator {gravity_config};
  Scalar const dt = 0.01;
  auto const gravity_result = gravity_simulator.step(scene, dt);
  auto const& falling = gravity_result.snapshot->body(EntityId {11});
  Vector3 const expected_velocity =
    (2.0 * Vector3::UnitX() + dt * 2.0 * gravity_config.gravity)
    / (2.0 * (1.0 + dt * gravity_config.damping));
  require(falling.motion().linear.isApprox(expected_velocity, 1e-10));
  require(falling.frameFromBody().position.isApprox(dt * expected_velocity, 1e-10));
  for (Scalar const invalid : {-1.0, std::numeric_limits<Scalar>::infinity(),
                               std::numeric_limits<Scalar>::quiet_NaN()}) {
    bool rejected = false;
    try {
      simulation_config_t config;
      config.damping = invalid;
      (void)Simulator {config};
    } catch (std::invalid_argument const&) {
      rejected = true;
    }
    require(rejected);
  }
}

// A smoothed 10 cm cube dropped onto the ground with one edge low. The point
// model rocks on the curved DSF face; the 6D patch model damps it.
stacking_core::Scalar rocking_speed(
  stacking_core::simulation_contact_model_e model) {
  using namespace stacking_core;
  Matrix3X nodes(3, 8);
  nodes <<
    -0.05, -0.05, -0.05, -0.05, 0.05, 0.05, 0.05, 0.05,
    -0.05, -0.05, 0.05, 0.05, -0.05, -0.05, 0.05, 0.05,
    -0.05, 0.05, -0.05, 0.05, -0.05, 0.05, -0.05, 0.05;
  std::vector<geometry_config_t> geometries;
  geometries.push_back(dsf_vert_geometry_config_t {
    .properties = geometry_properties_t {
      .id = GeometryId {4},
      .body_from_geometry = pose_t {},
      .material = material_t {.friction = 0.6},
    },
    .nodes = nodes,
    .sharpness = 100,
  });
  auto const cube = std::make_shared<BodyModel>(body_model_config_t {
    .id = BodyModelId {4},
    .inertial = inertial_t {
      .body_from_inertial = pose_t {},
      .mass = 1.0,
      .inertia = (0.01 / 6.0) * Matrix3::Identity(),
    },
    .geometries = std::move(geometries),
  });

  Scalar const tilt = 0.05;
  std::vector<BodyInstance> bodies;
  bodies.emplace_back(body_instance_config_t {
    .id = EntityId {10},
    .model = ground_model(),
    .frame_from_body = pose_t {},
    .motion = motion_t {},
    .mobility = mobility_e::static_body,
  });
  bodies.emplace_back(body_instance_config_t {
    .id = EntityId {11},
    .model = cube,
    .frame_from_body = pose_t {
      Vector3 {0.0, 0.0, 0.05 * (std::cos(tilt) + std::sin(tilt))},
      Quaternion {Eigen::AngleAxisd(tilt, Vector3::UnitX())}},
    .motion = motion_t {},
    .mobility = mobility_e::dynamic,
  });
  SceneSnapshot const scene {scene_snapshot_config_t {
    .frame = FrameId {1},
    .bodies = std::move(bodies),
  }};

  simulation_config_t config;
  config.contact.model = model;
  Simulator simulator {config};
  simulation_result_t const result = simulator.step_n(scene, 0.01, 60);
  require(result.solver.converged);
  require(result.contacts.size() == 1);
  return result.snapshot->body(EntityId {11}).motion().angular.norm();
}

void test_patch_contact() {
  using namespace stacking_core;
  require(rocking_speed(simulation_contact_model_e::single_point) > 0.1);
  require(rocking_speed(simulation_contact_model_e::limit_surface_6d) < 1e-3);
}

// A near-spherical DSF rolling along x. Its patch is a circle, so the patch
// axes are arbitrary and flip between steps; the warm start must follow them
// instead of steering the ball sideways.
void test_straight_rolling() {
  using namespace stacking_core;
  Scalar const p = (1.0 + std::sqrt(5.0)) / 2.0;
  Matrix3X nodes(3, 12);
  nodes <<
    0, 0, 0, 0, 1, -1, 1, -1, p, p, -p, -p,
    1, -1, 1, -1, p, p, -p, -p, 0, 0, 0, 0,
    p, p, -p, -p, 0, 0, 0, 0, 1, -1, 1, -1;
  nodes *= 0.05 / std::sqrt(1.0 + p * p);
  std::vector<geometry_config_t> geometries;
  geometries.push_back(dsf_vert_geometry_config_t {
    .properties = geometry_properties_t {
      .id = GeometryId {4},
      .body_from_geometry = pose_t {},
      .material = material_t {.friction = 0.6},
    },
    .nodes = nodes,
    .sharpness = 4,
  });
  auto const ball = std::make_shared<BodyModel>(body_model_config_t {
    .id = BodyModelId {4},
    .inertial = inertial_t {
      .body_from_inertial = pose_t {},
      .mass = 1.0,
      .inertia = 0.001 * Matrix3::Identity(),
    },
    .geometries = std::move(geometries),
  });

  Scalar const radius = 0.0523;
  std::vector<BodyInstance> bodies;
  bodies.emplace_back(body_instance_config_t {
    .id = EntityId {10},
    .model = ground_model(),
    .frame_from_body = pose_t {},
    .motion = motion_t {},
    .mobility = mobility_e::static_body,
  });
  bodies.emplace_back(body_instance_config_t {
    .id = EntityId {11},
    .model = ball,
    .frame_from_body = pose_t {
      Vector3 {0.0, 0.0, radius}, Quaternion::Identity()},
    .motion = motion_t {
      .linear = Vector3 {0.5, 0.0, 0.0},
      .angular = Vector3 {0.0, 0.5 / radius, 0.0},
    },
    .mobility = mobility_e::dynamic,
  });
  SceneSnapshot const scene {scene_snapshot_config_t {
    .frame = FrameId {1},
    .bodies = std::move(bodies),
  }};

  simulation_config_t config;
  config.contact.model = simulation_contact_model_e::limit_surface_6d;
  Simulator simulator {config};
  simulation_result_t const result = simulator.step_n(scene, 0.01, 50);
  BodyInstance const& rolled = result.snapshot->body(EntityId {11});
  require(rolled.frameFromBody().position.x() > 0.1);
  require(std::abs(rolled.frameFromBody().position.y()) < 1e-9);
}

}  // namespace

int main() {
  using namespace stacking_core;
  test_damping();
  test_patch_contact();
  test_straight_rolling();

  pose_t const integrated = integrate_pose(
    pose_t {Vector3 {1.0, 2.0, 3.0}, Quaternion::Identity()},
    motion_t {
      .linear = Vector3 {0.5, -1.0, 2.0},
      .angular = Vector3::UnitZ(),
    },
    0.2);
  require(integrated.position.isApprox(Vector3 {1.1, 1.8, 3.4}));
  require(integrated.orientation.isApprox(Quaternion {
    Eigen::AngleAxisd(0.2, Vector3::UnitZ())}));

  bool rejected_negative_dt = false;
  try {
    (void)integrate_pose(pose_t {}, motion_t {}, -0.1);
  } catch (std::invalid_argument const&) {
    rejected_negative_dt = true;
  }
  require(rejected_negative_dt);

  std::shared_ptr<BodyModel const> const model = model_without_inertial();
  std::vector<BodyInstance> bodies;
  bodies.emplace_back(body_instance_config_t {
    .id = EntityId {1},
    .model = model,
    .frame_from_body = pose_t {},
    .motion = motion_t {.linear = Vector3::UnitX()},
    .mobility = mobility_e::kinematic,
  });
  bodies.emplace_back(body_instance_config_t {
    .id = EntityId {2},
    .model = model,
    .frame_from_body = pose_t {Vector3::UnitY(), Quaternion::Identity()},
    .motion = motion_t {.linear = Vector3::UnitY()},
    .mobility = mobility_e::static_body,
  });
  SceneSnapshot const scene {scene_snapshot_config_t {
    .frame = FrameId {1},
    .bodies = std::move(bodies),
  }};
  Simulator simulator;
  simulation_result_t const result = simulator.step(scene, 0.1);
  require(result.snapshot->body(EntityId {1}).frameFromBody().position.isApprox(
    Vector3 {0.1, 0.0, 0.0}));
  require(result.snapshot->body(EntityId {1}).motion().linear.isApprox(
    Vector3::UnitX()));
  require(result.snapshot->body(EntityId {2}).frameFromBody().position.isApprox(
    Vector3::UnitY()));

  Simulator repeated_sim;
  simulation_result_t repeated = repeated_sim.step(scene, 0.1);
  repeated = repeated_sim.step(*repeated.snapshot, 0.1);
  repeated = repeated_sim.step(*repeated.snapshot, 0.1);
  Simulator batch_sim;
  simulation_result_t const batch = batch_sim.step_n(scene, 0.1, 3);
  BodyInstance const& repeated_body =
    repeated.snapshot->body(EntityId {1});
  BodyInstance const& batch_body = batch.snapshot->body(EntityId {1});
  require(batch_body.frameFromBody().position.isApprox(
    repeated_body.frameFromBody().position, 0.0));
  require(batch_body.frameFromBody().orientation.coeffs().isApprox(
    repeated_body.frameFromBody().orientation.coeffs(), 0.0));
  require(batch_body.motion().linear.isApprox(
    repeated_body.motion().linear, 0.0));
  require(batch_body.mobility() == mobility_e::kinematic);

  simulation_result_t const unchanged = simulator.step_n(scene, -1.0, 0);
  require(unchanged.snapshot.get() != &scene);
  require(unchanged.snapshot->frame() == scene.frame());
  require(unchanged.snapshot->bodyCount() == scene.bodyCount());
  require(unchanged.snapshot->body(EntityId {1}).modelPtr() ==
    scene.body(EntityId {1}).modelPtr());
  require(unchanged.snapshot->body(EntityId {1}).frameFromBody().position.isApprox(
    scene.body(EntityId {1}).frameFromBody().position, 0.0));
  require(unchanged.snapshot->body(EntityId {2}).motion().linear.isApprox(
    scene.body(EntityId {2}).motion().linear, 0.0));
  require(unchanged.contacts.empty());
  require(unchanged.solver.iters == 0);
  require(unchanged.solver.converged);

  bool rejected_batch_dt = false;
  try {
    (void)simulator.step_n(scene, -0.1, 1);
  } catch (std::invalid_argument const&) {
    rejected_batch_dt = true;
  }
  require(rejected_batch_dt);

  std::vector<BodyInstance> invalid_bodies;
  invalid_bodies.emplace_back(body_instance_config_t {
    .id = EntityId {3},
    .model = model,
    .frame_from_body = pose_t {},
    .motion = motion_t {},
    .mobility = mobility_e::dynamic,
  });
  SceneSnapshot const invalid_scene {scene_snapshot_config_t {
    .frame = FrameId {1},
    .bodies = std::move(invalid_bodies),
  }};
  bool rejected_missing_inertial = false;
  try {
    (void)simulator.step(invalid_scene, 0.1);
  } catch (std::invalid_argument const&) {
    rejected_missing_inertial = true;
  }
  require(rejected_missing_inertial);

  // Per-body error_reduction_ratio: a contact uses the larger of its two
  // bodies' ratios, so overriding only one body leaves the contact unchanged.
  simulation_config_t erp_config;
  Scalar const default_speed = separation_speed(erp_config);
  require(default_speed > 0.0);

  simulation_config_t one_override = erp_config;
  one_override.contact.body_error_reduction_ratio.emplace(EntityId {11}, 0.0);
  require(separation_speed(one_override) == default_speed);

  simulation_config_t both_override = one_override;
  both_override.contact.body_error_reduction_ratio.emplace(EntityId {10}, 0.0);
  require(separation_speed(both_override) < default_speed);

  simulation_config_t raised = erp_config;
  raised.contact.body_error_reduction_ratio.emplace(EntityId {10}, 1.0);
  require(separation_speed(raised) > default_speed);

  bool rejected_body_ratio = false;
  try {
    simulation_config_t invalid = erp_config;
    invalid.contact.body_error_reduction_ratio.emplace(EntityId {10}, 1.5);
    (void)Simulator {invalid};
  } catch (std::invalid_argument const&) {
    rejected_body_ratio = true;
  }
  require(rejected_body_ratio);
}
