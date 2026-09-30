// End-to-end warmed query timing, including synchronous upload and download.
#include <chrono>
#include <iostream>
#include <numbers>
#include <stacking_core/cuda.hpp>
#include <stacking_core/geometry/dsf_vert.hpp>
using namespace stacking_core;
int main() {
  CudaContext context;
  Matrix3X nodes(3, 32);
  for (int i = 0; i < 32; ++i) {
    double z = 1 - 2 * (i + .5) / 32, a = i * std::numbers::pi * (3 - std::sqrt(5.));
    nodes.col(i) = Vector3(std::sqrt(1 - z * z) * std::cos(a),
                           .7 * std::sqrt(1 - z * z) * std::sin(a), .5 * z);
  }
  auto model = std::make_shared<BodyModel>(body_model_config_t{
      .id = BodyModelId{1},
      .inertial = inertial_t{},
      .geometries = {dsf_vert_geometry_config_t{
          .properties = {.id = GeometryId{1}}, .nodes = nodes, .sharpness = 20}}});
  for (unsigned batch : {32, 128, 512}) {
    auto cap = cuda_capacity_t::small(batch);
    cap.bodies = 2;
    cap.geometries = 2;
    cap.pairs = 1;
    cap.contacts = 1;
    cap.incidences = 2;
    auto workspace = context.create_workspace(cap);
    std::vector<cuda_scene_item_t> scenes;
    std::vector<cuda_query_t> queries;
    for (unsigned i = 0; i < batch; ++i) {
      auto snapshot = std::make_shared<SceneSnapshot>(scene_snapshot_config_t{
          .frame = FrameId{1},
          .bodies = {
              BodyInstance(body_instance_config_t{.id = EntityId{1}, .model = model}),
              BodyInstance(body_instance_config_t{
                  .id = EntityId{2},
                  .model = model,
                  .frame_from_body = {
                      Vector3(2.5, .1 + .001 * (i % 17), .2),
                      Quaternion(Eigen::AngleAxisd(.3, Vector3::UnitY()))}})}});
      scenes.push_back({i, SceneView(snapshot, {EntityId{1}, EntityId{2}}), {}});
      cuda_query_t q;
      q.kind = cuda_query_kind_e::contact;
      q.job = i;
      q.second = 1;
      queries.push_back(q);
    }
    (void)workspace->upload(scenes);
    for (int i = 0; i < 5; ++i)
      (void)workspace->evaluate(queries);
    constexpr int repeats = 30;
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i)
      (void)workspace->evaluate(queries);
    auto ms = std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - start)
                  .count() /
              repeats;
    auto results = workspace->evaluate(queries);
    unsigned failed = 0, converged = 0;
    double iterations = 0, residual = 0;
    for (auto const& r : results) {
      iterations += r.iters;
      residual = std::max(residual, double(r.residual));
      failed += r.status != cuda_query_status_e::success;
      converged += r.termination == cuda_termination_e::converged;
    }
    std::cout << "batch=" << batch << " ms=" << ms << " queries/s=" << 1000 * batch / ms
              << " failed=" << failed << " converged=" << converged
              << " mean_iters=" << iterations / batch << " max_residual=" << residual
              << '\n';
    if (failed)
      return 1;
  }
}
