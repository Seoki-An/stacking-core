#include "../../src/cuda/packing.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <source_location>
#include <stacking_core/posegen/cuda.hpp>
#include <stdexcept>
#include <string>

void test_device_append();
namespace {
using namespace stacking_core;
void require(bool value, std::source_location loc = std::source_location::current()) {
  if (!value)
    throw std::runtime_error("CUDA test failed at line " + std::to_string(loc.line()));
}
template <typename Exception, typename Function> void throws(Function function) {
  try {
    function();
  } catch (Exception const&) {
    return;
  }
  throw std::runtime_error("expected exception was not raised");
}
std::shared_ptr<BodyModel const> model(std::size_t count = 8, double scale = 1,
                                       bool compound = false) {
  Matrix3X nodes(3, count);
  for (std::size_t n = 0; n < count; ++n)
    nodes.col(n) =
        Vector3(2 + scale * ((n & 1) ? 1 : -1), 3 + scale * ((n & 2) ? 1 : -1),
                4 + scale * ((n & 4) ? 1 : -1));
  pose_t local(Vector3(0.3, -0.4, 0.7),
               Quaternion(Eigen::AngleAxisd(0.4, Vector3::UnitZ())));
  std::vector<geometry_config_t> geometries;
  geometries.push_back(
      dsf_vert_geometry_config_t{.properties = {.id = GeometryId{8},
                                                .body_from_geometry = local,
                                                .material = {.friction = 0.7}},
                                 .nodes = nodes,
                                 .sharpness = 2,
                                 .epsilon = 1e-12});
  if (compound) {
    geometries.push_back(point_geometry_config_t{
        .properties = {.id = GeometryId{9}, .body_from_geometry = local}});
    geometries.push_back(plane_geometry_config_t{
        .properties = {.id = GeometryId{10}, .body_from_geometry = local}});
  }
  return std::make_shared<BodyModel>(
      body_model_config_t{.id = BodyModelId{7},
                          .inertial = inertial_t{.body_from_inertial = local,
                                                 .mass = scale,
                                                 .inertia = 2 * Matrix3::Identity()},
                          .geometries = std::move(geometries)});
}
SceneView scene(std::vector<std::shared_ptr<BodyModel const>> models) {
  std::vector<BodyInstance> bodies;
  std::vector<EntityId> ids;
  for (std::size_t i = 0; i < models.size(); ++i) {
    ids.push_back(EntityId{100 + i});
    bodies.emplace_back(body_instance_config_t{
        .id = ids.back(),
        .model = models[i],
        .frame_from_body = pose_t{Vector3(1, 2, i + 1), Quaternion::Identity()},
        .motion = {Vector3(0.1, 0.2, 0.3), Vector3(0.4, 0.5, 0.6)},
        .mobility = mobility_e::kinematic});
  }
  return SceneView(std::make_shared<SceneSnapshot>(scene_snapshot_config_t{
                       .frame = FrameId{42}, .bodies = std::move(bodies)}),
                   ids);
}
void test_packing() {
  throws<std::invalid_argument>([] { (void)cuda_detail::pack_scalar(1e40); });
  throws<std::invalid_argument>([] {
    (void)cuda_detail::pack_pose(pose_t{Vector3(1e40, 0, 0), Quaternion::Identity()});
  });
  for (std::size_t n : {8, 32, 33, 48, 64}) {
    auto source = model(n, 1, true);
    auto packed = pack_cuda_model(*source);
    require(packed.geometries.size() == 3);
    auto const& dsf =
        static_cast<DsfVertGeometry const&>(source->geometry(std::size_t{0}));
    auto const& g = packed.geometries.front();
    require(g.node_count == n && g.node_stride == (n <= 32 ? 32 : 64));
    require(g.sharpness == 2 && g.epsilon == 1e-12f && g.friction == 0.7f);
    require(packed.model.has_inertial && packed.model.mass == 1);
    require(packed.model.inertia[0] == 2 && packed.model.inertia[8] == 2);
    for (std::size_t i = 0; i < n; ++i) {
      require(packed.node_x[i] == static_cast<float>(dsf.nodes()(0, i)));
      require(packed.node_y[i] == static_cast<float>(dsf.nodes()(1, i)));
      require(packed.node_z[i] == static_cast<float>(dsf.nodes()(2, i)));
    }
    auto local = cuda_detail::pack_pose(dsf.bodyFromGeometry());
    for (int i = 0; i < 7; ++i)
      require(g.body_from_geometry.value[i] == local.value[i]);
    for (std::size_t i = n; i < g.node_stride; ++i)
      require(packed.node_x[i] == 0 && packed.node_y[i] == 0 && packed.node_z[i] == 0);
    require(packed.geometries[1].kind == cuda_geometry_e::point);
    require(packed.geometries[2].kind == cuda_geometry_e::plane);
    require(packed.geometries[2].bounds.kind == 2 && packed.model.bounds.kind == 2);
  }
  throws<std::length_error>([] { (void)pack_cuda_model(*model(65)); });
  auto bad = cuda_capacity_t::small();
  bad.bodies = 0;
  throws<std::invalid_argument>([&] { cuda_detail::validate_capacity(bad); });
  throws<std::overflow_error>([] {
    (void)cuda_detail::checked_product(std::numeric_limits<std::size_t>::max(), 2);
  });
  require(cuda_capacity_t::medium(3).bodies == 64);
}
void test_workspace() {
  std::unique_ptr<CudaWorkspace> workspace;
  std::weak_ptr<SceneSnapshot const> retained;
  {
    CudaContext context;
    auto first = model(8, 1, true), different = model(48, 2);
    auto a = context.cache_model(first);
    require(context.cache_model(first) == a && context.model_count() == 1);
    auto b = context.cache_model(different);
    require(b != a &&
            context.model_count() == 2); // same model ID, different object/content
    auto roundtrip = context.download_model(b);
    require(roundtrip.model.mass == 2 && roundtrip.geometries[0].node_count == 48);
    require(roundtrip.node_z == pack_cuda_model(*different).node_z);
    auto cap = cuda_capacity_t::small(3);
    cap.bodies = 2;
    cap.geometries = 4;
    workspace = context.create_workspace(cap);
    auto good = scene({first, different});
    retained = good.snapshotPtr();
    auto overflow = scene({first, first, first});
    auto unsupported = scene({model(65)});
    std::vector<cuda_scene_item_t> items{
        {91, good, {1, 2}}, {92, overflow, {}}, {93, unsupported, {}}};
    auto status = workspace->upload(items);
    require(status[0].status == cuda_status_e::ready && status[0].geometry_count == 4);
    require(status[1].status == cuda_status_e::capacity_overflow &&
            status[1].resource == cuda_resource_e::bodies);
    require(status[2].status == cuda_status_e::unsupported_input &&
            status[2].resource == cuda_resource_e::dsf_nodes);
    require(context.model_count() == 2); // failed jobs do not cache partial models
    auto packed = workspace->download();
    require(packed.jobs[0].frame == 42 && packed.jobs[0].request_id == 91);
    require(packed.bodies[0].entity == 100 && packed.bodies[0].tags == 1);
    require(packed.bodies[1].tags == 2 && packed.bodies[1].geometry_offset == 3);
    require(packed.bodies[0].linear[2] == 0.3f && packed.bodies[0].angular[1] == 0.5);
    require(packed.bodies[0].frame_from_body.value[2] == 1);
    require(packed.bodies[0].model != packed.bodies[1].model);
    for (std::size_t i = 2; i < packed.bodies.size(); ++i)
      require(!packed.bodies[i].active);
    for (std::size_t i = 4; i < packed.geometries.size(); ++i)
      require(!packed.geometries[i].active);
    auto medium = context.create_workspace(cuda_capacity_t::medium(2));
    auto reversed = SceneView(good.snapshotPtr(), {EntityId{101}, EntityId{100}});
    auto medium_status =
        medium->upload(std::vector<cuda_scene_item_t>{{96, reversed, {2, 1}}});
    require(medium_status[0].status == cuda_status_e::ready);
    auto larger = medium->download();
    require(larger.bodies[0].entity == 101 && larger.bodies[0].tags == 2);
    require(larger.bodies[1].entity == 100 && larger.bodies[1].geometry_offset == 1);
    for (int i = 0; i < 7; ++i)
      require(larger.bodies[0].frame_from_body.value[i] ==
              packed.bodies[1].frame_from_body.value[i]);
    throws<std::invalid_argument>([&] {
      (void)workspace->upload(std::vector<cuda_scene_item_t>{{97, good, {1}}});
    });
    auto too_many = items;
    too_many.push_back(items.front());
    throws<std::length_error>([&] { (void)workspace->upload(too_many); });
    auto geometry_overflow = scene({first, first});
    auto errors = workspace->upload(
        std::vector<cuda_scene_item_t>{{94, geometry_overflow, {}}, {95, good, {}}});
    require(errors[0].resource == cuda_resource_e::geometries &&
            errors[0].required == 6);
    require(errors[1].status == cuda_status_e::ready);
    require(!workspace->download().bodies[0].active);
    // Independent request order, correct roles, and shared CPU input validation.
    posegen_batch_item_t item{17, {good, EntityId{101}, {EntityId{100}}, {}}, {}};
    auto prepared = upload_posegen_batch(*workspace, std::span(&item, 1));
    require(prepared[0].status == cuda_status_e::ready);
    require(workspace->download().bodies[0].tags == 2);
    require(workspace->download().bodies[1].tags == 1);
    item.config.force_solver.method = posegen_force_solver_e::interior_point;
    throws<std::invalid_argument>(
        [&] { (void)upload_posegen_batch(*workspace, std::span(&item, 1)); });
    item.config.force_solver.method = posegen_force_solver_e::graph_admm;
    item.problem.boundaries.push_back(EntityId{100});
    throws<std::invalid_argument>(
        [&] { (void)upload_posegen_batch(*workspace, std::span(&item, 1)); });
  }
  // Device resources and source snapshots outlive the public context wrapper.
  require(!retained.expired());
  require(workspace->download().jobs[0].request_id == 17);
  auto bytes = workspace->allocated_bytes();
  auto small = scene({model()});
  (void)workspace->upload(std::vector<cuda_scene_item_t>{{20, small, {}}});
  require(retained.expired() && workspace->allocated_bytes() == bytes);
  auto reused = workspace->download();
  require(!reused.bodies[1].active && reused.bodies[1].tags == 0);
  require(reused.bodies[1].frame_from_body.value[6] == 1);
  require(reused.jobs[1].status == cuda_status_e::inactive &&
          reused.jobs[1].body_count == 0);
  require(reused.jobs[0].pair_count == 0 && reused.jobs[0].contact_count == 0);
  (void)workspace->upload({});
  require(workspace->download().jobs[0].status == cuda_status_e::inactive);
}
} // namespace
int main(int argc, char**) {
  try {
    test_packing();
    if (argc > 1)
      return 0;
    if (cuda_devices().empty())
      return 77;
    test_workspace();
    test_device_append();
    std::cout << "CUDA packing, lifetime, reuse, roles, and overflow checks passed\n";
  } catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
