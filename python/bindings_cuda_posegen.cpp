#include "bindings_common.hpp"
#ifdef STACKING_CORE_ENABLE_CUDA
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>
#include <stacking_core/posegen/cuda_pose_generator.hpp>
namespace stacking_core::python {
void bind_cuda_posegen(nb::module_ &module) {
  nb::enum_<cuda_posegen_status_e>(module, "CudaPosegenStatus")
      .value("converged", cuda_posegen_status_e::converged)
      .value("iteration_limit", cuda_posegen_status_e::iteration_limit)
      .value("geometry_failure", cuda_posegen_status_e::geometry_failure)
      .value("numerical_failure", cuda_posegen_status_e::numerical_failure)
      .value("capacity_overflow", cuda_posegen_status_e::capacity_overflow)
      .value("unsupported_input", cuda_posegen_status_e::unsupported_input)
      .value("precision_limit", cuda_posegen_status_e::precision_limit);
  nb::class_<cuda_posegen_result_t>(module, "CudaPosegenResult")
      .def_ro("request_id", &cuda_posegen_result_t::request_id)
      .def_ro("status", &cuda_posegen_result_t::status)
      .def_ro("job", &cuda_posegen_result_t::job)
      .def_ro("geometry_rejections",
              &cuda_posegen_result_t::geometry_rejections)
      .def_ro("failed_query", &cuda_posegen_result_t::failed_query)
      .def_ro("failed_feature", &cuda_posegen_result_t::failed_feature)
      .def_ro("result", &cuda_posegen_result_t::result)
      .def_ro("objective", &cuda_posegen_result_t::objective)
      .def_ro("gradient", &cuda_posegen_result_t::gradient)
      .def_ro("hessian", &cuda_posegen_result_t::hessian);
  nb::class_<CudaPoseGenerator>(module, "CudaPoseGenerator")
      .def(nb::init<cuda_capacity_t, int>(), nb::arg("capacity"),
           nb::arg("device") = 0)
      .def_prop_ro("allocated_bytes", &CudaPoseGenerator::allocated_bytes)
      .def(
          "solve",
          [](CudaPoseGenerator &self,
             std::vector<posegen_batch_item_t> const &items) {
            return self.solve(items);
          },
          nb::arg("items"), nb::call_guard<nb::gil_scoped_release>());
}
} // namespace stacking_core::python
#endif
