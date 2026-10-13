#include "bindings_common.hpp"
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#ifdef STACKING_CORE_ENABLE_CUDA
#include "bindings_posegen.hpp"
#include <nanobind/stl/unique_ptr.h>
#include <stacking_core/posegen/cuda.hpp>
#endif

namespace stacking_core::python {
void bind_cuda_force(nb::module_& module);
void bind_cuda_planner(nb::module_& module);
void bind_cuda_simulation(nb::module_& module);
void bind_cuda_posegen(nb::module_& module);
void bind_cuda(nb::module_& module) {
  module.def("cuda_capabilities", [] {
    nb::dict result;
    result["posegen_solve"] = false;
    result["posegen_experimental"] = false;
    result["sceneid_scan"] = false;
    result["simulation_solve"] = false;
    result["simulation_constraints_3d"] = false;
    result["simulation_experimental"] = false;
    result["simulation_contacts_4d"] = false;
    result["simulation_contacts_6d"] = false;
    nb::list devices;
    result["error"] = nb::none();
#ifdef STACKING_CORE_ENABLE_CUDA
    result["compiled"] = true;
    result["posegen_solve"] = true;
    result["simulation_constraints_3d"] = true;
    result["simulation_solve"] = true;
    result["simulation_experimental"] = true;
    result["simulation_contacts_4d"] = true;
    result["simulation_contacts_6d"] = true;
    result["posegen_experimental"] = true;
    result["sceneid_scan"] = true;
    result["batch_preparation"] = true;
    result["geometry_queries"] = true;
    result["force_graph_solve"] = true;
    result["geometry_precision"] = "float32";
    try {
      for (auto const& info : cuda_devices()) {
        nb::dict device;
        device["index"] = info.index;
        device["name"] = info.name;
        device["major"] = info.major;
        device["minor"] = info.minor;
        device["memory_bytes"] = info.memory_bytes;
        devices.append(device);
      }
    } catch (std::exception const& error) {
      result["error"] = error.what();
    }
#else
    result["compiled"] = false;
    result["batch_preparation"] = false;
    result["geometry_queries"] = false;
    result["force_graph_solve"] = false;
    result["geometry_precision"] = nb::none();
#endif
    result["devices"] = devices;
    return result;
  });
#ifdef STACKING_CORE_ENABLE_CUDA
  nb::enum_<cuda_status_e>(module, "CudaStatus")
      .value("inactive", cuda_status_e::inactive)
      .value("ready", cuda_status_e::ready)
      .value("capacity_overflow", cuda_status_e::capacity_overflow)
      .value("unsupported_input", cuda_status_e::unsupported_input);
  nb::enum_<cuda_resource_e>(module, "CudaResource")
      .value("none", cuda_resource_e::none)
      .value("bodies", cuda_resource_e::bodies)
      .value("geometries", cuda_resource_e::geometries)
      .value("dsf_nodes", cuda_resource_e::dsf_nodes)
      .value("pairs", cuda_resource_e::pairs)
      .value("contacts", cuda_resource_e::contacts)
      .value("incidences", cuda_resource_e::incidences);
  nb::class_<cuda_capacity_t>(module, "CudaCapacity")
      .def(nb::init<>())
      .def_static("small", &cuda_capacity_t::small, nb::arg("batch") = 1)
      .def_static("medium", &cuda_capacity_t::medium, nb::arg("batch") = 1)
      .def_rw("batch", &cuda_capacity_t::batch)
      .def_rw("bodies", &cuda_capacity_t::bodies)
      .def_rw("geometries", &cuda_capacity_t::geometries)
      .def_rw("pairs", &cuda_capacity_t::pairs)
      .def_rw("contacts", &cuda_capacity_t::contacts)
      .def_rw("incidences", &cuda_capacity_t::incidences);
  nb::class_<cuda_job_t>(module, "CudaJobStatus")
      .def_ro("request_id", &cuda_job_t::request_id)
      .def_ro("frame", &cuda_job_t::frame)
      .def_ro("status", &cuda_job_t::status)
      .def_ro("resource", &cuda_job_t::resource)
      .def_ro("required", &cuda_job_t::required)
      .def_ro("capacity", &cuda_job_t::capacity)
      .def_ro("body_count", &cuda_job_t::body_count)
      .def_ro("geometry_count", &cuda_job_t::geometry_count);
  nb::class_<posegen_batch_item_t>(module, "CudaPosegenBatchItem")
      .def(
          "__init__",
          [](posegen_batch_item_t* self, std::uint64_t id,
             python_posegen_problem_t const& p, posegen_config_t const& config) {
            new (self) posegen_batch_item_t{id, p.value, config};
          },
          nb::arg("request_id"), nb::arg("problem"), nb::arg("config"));
  nb::enum_<cuda_query_kind_e>(module, "CudaQueryKind")
      .value("geometry_support", cuda_query_kind_e::geometry_support)
      .value("body_support", cuda_query_kind_e::body_support)
      .value("contact", cuda_query_kind_e::contact)
      .value("hausdorff", cuda_query_kind_e::hausdorff)
      .value("ground", cuda_query_kind_e::ground)
      .value("box", cuda_query_kind_e::box);
  nb::enum_<cuda_query_status_e>(module, "CudaQueryStatus")
      .value("success", cuda_query_status_e::success)
      .value("invalid_input", cuda_query_status_e::invalid_input)
      .value("inactive_job", cuda_query_status_e::inactive_job)
      .value("unsupported_geometry", cuda_query_status_e::unsupported_geometry)
      .value("nonfinite", cuda_query_status_e::nonfinite)
      .value("ill_conditioned", cuda_query_status_e::ill_conditioned);
  nb::enum_<cuda_termination_e>(module, "CudaTermination")
      .value("converged", cuda_termination_e::converged)
      .value("iteration_limit", cuda_termination_e::iteration_limit)
      .value("stalled", cuda_termination_e::stalled);
  nb::class_<cuda_direction_config_t>(module, "CudaDirectionConfig")
      .def(nb::init<>())
      .def_rw("max_iters", &cuda_direction_config_t::max_iters)
      .def_rw("dir_tol", &cuda_direction_config_t::dir_tol)
      .def_rw("radius_init", &cuda_direction_config_t::radius_init)
      .def_rw("subproblem_tol", &cuda_direction_config_t::subproblem_tol)
      .def_rw("gain_lower", &cuda_direction_config_t::gain_lower)
      .def_rw("gain_upper", &cuda_direction_config_t::gain_upper)
      .def_rw("radius_reduction", &cuda_direction_config_t::radius_reduction)
      .def_rw("radius_expansion", &cuda_direction_config_t::radius_expansion);
  nb::class_<cuda_query_t>(module, "CudaQuery")
      .def(nb::init<>())
      .def_rw("kind", &cuda_query_t::kind)
      .def_rw("job", &cuda_query_t::job)
      .def_rw("first", &cuda_query_t::first)
      .def_rw("second", &cuda_query_t::second)
      .def_rw("geometry_first", &cuda_query_t::geometry_first)
      .def_rw("geometry_second", &cuda_query_t::geometry_second)
      .def_rw("bound", &cuda_query_t::bound)
      .def_prop_rw(
          "direction",
          [](cuda_query_t const& q) { return Eigen::Vector3f(q.direction); },
          [](cuda_query_t& q, Vector3 const& value) {
            for (int i = 0; i < 3; ++i)
              q.direction[i] = value[i];
          });
  nb::class_<cuda_query_result_t>(module, "CudaQueryResult")
      .def_ro("status", &cuda_query_result_t::status)
      .def_ro("termination", &cuda_query_result_t::termination)
      .def_ro("iters", &cuda_query_result_t::iters)
      .def_ro("residual", &cuda_query_result_t::residual)
      .def_ro("linear_residual", &cuda_query_result_t::linear_residual)
      .def_ro("height", &cuda_query_result_t::height)
      .def_ro("gap", &cuda_query_result_t::gap)
      .def_ro("geometry_first", &cuda_query_result_t::geometry_first)
      .def_ro("geometry_second", &cuda_query_result_t::geometry_second)
      .def_prop_ro(
          "point_first",
          [](cuda_query_result_t const& r) { return Eigen::Vector3f(r.point_first); })
      .def_prop_ro(
          "point_second",
          [](cuda_query_result_t const& r) { return Eigen::Vector3f(r.point_second); })
      .def_prop_ro(
          "normal",
          [](cuda_query_result_t const& r) { return Eigen::Vector3f(r.normal); })
      .def_prop_ro("ds_dx",
                   [](cuda_query_result_t const& r) {
                     using Matrix = Eigen::Matrix<float, 3, 3, Eigen::RowMajor>;
                     return Matrix(Eigen::Map<Matrix const>(r.ds_dx));
                   })
      .def_prop_ro("d_point_first",
                   [](cuda_query_result_t const& r) {
                     using Matrix = Eigen::Matrix<float, 3, 12, Eigen::RowMajor>;
                     return Matrix(Eigen::Map<Matrix const>(r.d_point_first));
                   })
      .def_prop_ro("d_point_second",
                   [](cuda_query_result_t const& r) {
                     using Matrix = Eigen::Matrix<float, 3, 12, Eigen::RowMajor>;
                     return Matrix(Eigen::Map<Matrix const>(r.d_point_second));
                   })
      .def_prop_ro("d_normal",
                   [](cuda_query_result_t const& r) {
                     using Matrix = Eigen::Matrix<float, 3, 12, Eigen::RowMajor>;
                     return Matrix(Eigen::Map<Matrix const>(r.d_normal));
                   })
      .def_prop_ro("d_gap", [](cuda_query_result_t const& r) {
        using Matrix = Eigen::Matrix<float, 1, 12, Eigen::RowMajor>;
        return Matrix(Eigen::Map<Matrix const>(r.d_gap));
      });
  nb::class_<cuda_pair_t>(module, "CudaPair")
      .def_ro("first", &cuda_pair_t::first)
      .def_ro("second", &cuda_pair_t::second);
  nb::class_<cuda_pair_batch_t>(module, "CudaPairBatch")
      .def_ro("jobs", &cuda_pair_batch_t::jobs)
      .def_ro("pairs", &cuda_pair_batch_t::pairs);
  nb::class_<cuda_body_t>(module, "CudaBody")
      .def_ro("entity", &cuda_body_t::entity)
      .def_ro("active", &cuda_body_t::active)
      .def_ro("model", &cuda_body_t::model)
      .def_ro("tags", &cuda_body_t::tags)
      .def_ro("geometry_offset", &cuda_body_t::geometry_offset)
      .def_ro("geometry_count", &cuda_body_t::geometry_count);
  nb::class_<cuda_geometry_instance_t>(module, "CudaGeometryInstance")
      .def_ro("active", &cuda_geometry_instance_t::active)
      .def_ro("body", &cuda_geometry_instance_t::body)
      .def_ro("geometry", &cuda_geometry_instance_t::geometry);
  nb::class_<cuda_batch_snapshot_t>(module, "CudaBatchSnapshot")
      .def_ro("jobs", &cuda_batch_snapshot_t::jobs)
      .def_ro("bodies", &cuda_batch_snapshot_t::bodies)
      .def_ro("geometries", &cuda_batch_snapshot_t::geometries);
  nb::class_<cuda_scene_item_t>(module, "CudaSceneItem")
      .def(nb::new_([](std::uint64_t request_id, SceneView scene,
                       std::vector<std::uint32_t> body_tags) {
             return cuda_scene_item_t{.request_id = request_id,
                                      .scene = std::move(scene),
                                      .body_tags = std::move(body_tags)};
           }),
           nb::arg("request_id"), nb::arg("scene"),
           nb::arg("body_tags") = std::vector<std::uint32_t>{});
  nb::class_<CudaWorkspace>(module, "CudaWorkspace")
      .def(
          "upload",
          [](CudaWorkspace& self, std::vector<cuda_scene_item_t> const& items) {
            return self.upload(items);
          },
          nb::arg("items"), nb::call_guard<nb::gil_scoped_release>())
      .def(
          "evaluate",
          [](CudaWorkspace& self, std::vector<cuda_query_t> const& queries,
             cuda_direction_config_t config) { return self.evaluate(queries, config); },
          nb::arg("queries"), nb::arg("config") = cuda_direction_config_t{},
          nb::call_guard<nb::gil_scoped_release>())
      .def("download", &CudaWorkspace::download,
           nb::call_guard<nb::gil_scoped_release>())
      .def("detect_pairs", &CudaWorkspace::detect_pairs, nb::arg("margin") = 0.,
           nb::arg("excluded_tags") = 0, nb::arg("candidate_tag") = 0,
           nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("capacity", &CudaWorkspace::capacity)
      .def_prop_ro("allocated_bytes", &CudaWorkspace::allocated_bytes)
      .def(
          "upload_posegen",
          [](CudaWorkspace& self, std::vector<posegen_batch_item_t> const& items) {
            return upload_posegen_batch(self, items);
          },
          nb::call_guard<nb::gil_scoped_release>());
  nb::class_<CudaContext>(module, "CudaContext")
      .def(nb::init<int>(), nb::arg("device") = 0)
      .def_prop_ro("model_count", &CudaContext::model_count)
      .def("create_workspace", &CudaContext::create_workspace,
           nb::call_guard<nb::gil_scoped_release>());
  bind_cuda_force(module);
  bind_cuda_planner(module);
  bind_cuda_posegen(module);
  bind_cuda_simulation(module);
#endif
}
} // namespace stacking_core::python
