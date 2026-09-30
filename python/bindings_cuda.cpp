#include "bindings_common.hpp"
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#ifdef STACKING_CORE_ENABLE_CUDA
#include "bindings_posegen.hpp"
#include <nanobind/stl/unique_ptr.h>
#include <stacking_core/posegen/cuda.hpp>
#endif

namespace stacking_core::python {
void bind_cuda(nb::module_& module) {
  module.def("cuda_capabilities", [] {
    nb::dict result;
    result["posegen_solve"] = false;
    result["simulation_solve"] = false;
    nb::list devices;
    result["error"] = nb::none();
#ifdef STACKING_CORE_ENABLE_CUDA
    result["compiled"] = true;
    result["batch_preparation"] = true;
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
  nb::class_<CudaWorkspace>(module, "CudaWorkspace")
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
#endif
}
} // namespace stacking_core::python
