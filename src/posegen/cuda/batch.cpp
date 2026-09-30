#include "../validation.hpp"
#include <algorithm>
#include <stacking_core/posegen/cuda.hpp>
#include <stdexcept>

namespace stacking_core {
std::vector<cuda_job_t>
upload_posegen_batch(CudaWorkspace& workspace,
                     std::span<posegen_batch_item_t const> items) {
  if (items.size() > workspace.capacity().batch)
    throw std::length_error("CUDA batch capacity exceeded; split the batch");
  std::vector<cuda_scene_item_t> scenes;
  scenes.reserve(items.size());
  for (auto const& item : items) {
    posegen_detail::validate_config(item.config);
    posegen_detail::validate_problem(item.problem);
    if (item.config.force_solver.method != posegen_force_solver_e::graph_admm)
      throw std::invalid_argument("CUDA posegen preparation supports only graph_admm");
    auto const& p = item.problem;
    cuda_scene_item_t scene{item.request_id, p.scene, {}};
    for (EntityId id : p.scene.entityIds()) {
      auto role = cuda_posegen_role_e::ordinary;
      if (id == p.candidate)
        role = cuda_posegen_role_e::candidate;
      else if (std::find(p.targets.begin(), p.targets.end(), id) != p.targets.end())
        role = cuda_posegen_role_e::target;
      else if (std::find(p.boundaries.begin(), p.boundaries.end(), id) !=
               p.boundaries.end())
        role = cuda_posegen_role_e::boundary;
      scene.body_tags.push_back(static_cast<std::uint32_t>(role));
    }
    scenes.push_back(std::move(scene));
  }
  return workspace.upload(scenes);
}
} // namespace stacking_core
