// Replay an isolated DSF pair at frozen poses; settings vary only in this tool.
#include "../src/cuda/workspace_access.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stacking_core/collision.hpp>
#include <stacking_core/cuda/context.hpp>
#include <stacking_core/geometry/dsf_vert.hpp>
using namespace stacking_core;
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  std::ifstream input(argv[1]);
  std::vector<BodyInstance> bodies;
  for (unsigned i = 0; i < 2; ++i) {
    unsigned count;
    int sharpness;
    double epsilon, pose[7];
    input >> count >> sharpness >> epsilon;
    for (auto &x : pose)
      input >> x;
    Matrix3X nodes(3, count);
    for (unsigned n = 0; n < count; ++n)
      for (int r = 0; r < 3; ++r)
        input >> nodes(r, n);
    if (!input)
      throw std::runtime_error("invalid pair fixture");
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
  auto scene = std::make_shared<SceneSnapshot>(
      scene_snapshot_config_t{FrameId{1}, std::move(bodies)});
  collision_pair_t pair{{EntityId{1}, GeometryId{1}},
                        {EntityId{2}, GeometryId{1}}};
  auto const &a = scene->body(0), &b = scene->body(1);
  auto const &ga = static_cast<DsfVertGeometry const &>(a.model().geometry(0));
  auto const &gb = static_cast<DsfVertGeometry const &>(b.model().geometry(0));
  auto residual = [](Vector3 delta, Vector3 n) {
    return (delta - n * delta.dot(n)).norm();
  };
  auto cpu = compute_contact(*scene, pair);
  std::cout << std::setprecision(17);
  std::cout << "{\"backend\":\"cpu\",\"max_iters\":50,\"gap\":" << cpu.gap
            << ",\"residual\":"
            << residual(cpu.point_first - cpu.point_second, cpu.normal)
            << "}\n";
  CudaContext context;
  auto workspace = context.create_workspace(cuda_capacity_t::small(1));
  cuda_scene_item_t item{0, SceneView(scene, {EntityId{1}, EntityId{2}}), {}};
  (void)workspace->upload(std::span(&item, 1));
  // Optional exact poses bypass host quaternion normalization for the GPU
  // replay. The CPU still consumes canonical normalized scene poses.
  cuda_pose_t raw[2];
  if (input >> raw[0].value[0]) {
    for (int k = 1; k < 14; ++k)
      input >> raw[k / 7].value[k % 7];
    if (!input)
      throw std::runtime_error("invalid raw poses");
    cuda_detail::workspace_access_t::run(
        *workspace,
        [&](cuda_detail::scene_data_t, cuda_body_t *data, cudaStream_t stream) {
          auto packed = std::vector<cuda_body_t>(2);
          if (cudaMemcpyAsync(packed.data(), data, 2 * sizeof(cuda_body_t),
                              cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
              cudaStreamSynchronize(stream) != cudaSuccess)
            throw std::runtime_error("download replay bodies");
          for (int i = 0; i < 2; ++i)
            packed[i].frame_from_body = raw[i];
          if (cudaMemcpyAsync(data, packed.data(), 2 * sizeof(cuda_body_t),
                              cudaMemcpyHostToDevice, stream) != cudaSuccess ||
              cudaStreamSynchronize(stream) != cudaSuccess)
            throw std::runtime_error("upload exact replay poses");
        });
  }
  cuda_query_t query;
  query.kind = cuda_query_kind_e::contact;
  query.second = 1;
  for (int max_iters : {50, 200, 1000}) {
    cuda_direction_config_t config;
    config.max_iters = max_iters;
    auto q = workspace->evaluate(std::span(&query, 1), config)[0];
    Vector3 n(q.normal[0], q.normal[1], q.normal[2]);
    n.normalize();
    auto sa = ga.support(n, a.frameFromBody());
    auto sb = gb.support(-n, b.frameFromBody());
    Vector3 delta = sb.s - sa.s;
    // For any unit n, this projected support separation is a lower bound
    // on distance between the convex DSFs, even without direction convergence.
    double separation = delta.dot(n);
    Vector3 gpu_a(q.point_first[0], q.point_first[1], q.point_first[2]);
    Vector3 gpu_b(q.point_second[0], q.point_second[1], q.point_second[2]);
    std::cout << "{\"backend\":\"gpu\",\"max_iters\":" << max_iters
              << ",\"iters\":" << q.iters << ",\"status\":" << int(q.status)
              << ",\"termination\":" << int(q.termination)
              << ",\"residual\":" << q.residual << ",\"gap\":" << q.gap
              << ",\"cpu_residual_at_gpu_normal\":" << residual(delta, n)
              << ",\"cpu_projected_separation\":" << separation
              << ",\"gpu_projected_separation\":" << (gpu_b - gpu_a).dot(n)
              << ",\"gap_difference\":" << std::abs(q.gap - cpu.gap)
              << ",\"normal_difference\":" << (n - cpu.normal).norm()
              << ",\"first_point_difference\":"
              << (gpu_a - cpu.point_first).norm()
              << ",\"second_point_difference\":"
              << (gpu_b - cpu.point_second).norm() << "}\n";
  }
}
