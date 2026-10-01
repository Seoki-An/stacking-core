#include "bindings_common.hpp"
#ifdef STACKING_CORE_ENABLE_CUDA
#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>
#include <stacking_core/posegen/cuda_force.hpp>

namespace stacking_core::python {
void bind_cuda_force(nb::module_ &module) {
  nb::class_<cuda_force_node_t>(module, "CudaForceNode")
      .def(nb::init<>())
      .def_rw("mass", &cuda_force_node_t::mass)
      .def_rw("boundary", &cuda_force_node_t::boundary);
  nb::class_<cuda_force_contact_t>(module, "CudaForceContact")
      .def(nb::init<>())
      .def_rw("first", &cuda_force_contact_t::first)
      .def_rw("second", &cuda_force_contact_t::second)
      .def_rw("jac", &cuda_force_contact_t::jac)
      .def_rw("gap", &cuda_force_contact_t::gap)
      .def_rw("friction", &cuda_force_contact_t::friction);
  nb::class_<cuda_force_state_t>(module, "CudaForceState")
      .def(nb::init<>())
      .def_rw("representative", &cuda_force_state_t::representative)
      .def_rw("force", &cuda_force_state_t::force)
      .def_rw("consensus_dual", &cuda_force_state_t::consensus_dual)
      .def_rw("auxiliary", &cuda_force_state_t::auxiliary)
      .def_rw("contact_dual", &cuda_force_state_t::contact_dual);
  nb::class_<cuda_force_problem_t>(module, "CudaForceProblem")
      .def(nb::init<>())
      .def_rw("request_id", &cuda_force_problem_t::request_id)
      .def_rw("candidate", &cuda_force_problem_t::candidate)
      .def_rw("nodes", &cuda_force_problem_t::nodes)
      .def_rw("contacts", &cuda_force_problem_t::contacts)
      .def_rw("config", &cuda_force_problem_t::config)
      .def_rw("warm_start", &cuda_force_problem_t::warm_start);
  nb::enum_<cuda_force_status_e>(module, "CudaForceStatus")
      .value("converged", cuda_force_status_e::converged)
      .value("iteration_limit", cuda_force_status_e::iteration_limit)
      .value("numerical_failure", cuda_force_status_e::numerical_failure)
      .value("invalid_job", cuda_force_status_e::invalid_job);
  nb::class_<cuda_force_result_t>(module, "CudaForceResult")
      .def_ro("job", &cuda_force_result_t::job)
      .def_ro("status", &cuda_force_result_t::status)
      .def_ro("solver", &cuda_force_result_t::solver)
      .def_ro("beta_contact", &cuda_force_result_t::beta_contact)
      .def_ro("beta_consensus", &cuda_force_result_t::beta_consensus)
      .def_ro("beta_updates", &cuda_force_result_t::beta_updates)
      .def_ro("factorizations", &cuda_force_result_t::factorizations)
      .def_ro("c_feq", &cuda_force_result_t::c_feq)
      .def_ro("c_comp", &cuda_force_result_t::c_comp)
      .def_ro("c_reg", &cuda_force_result_t::c_reg)
      .def_ro("cone_violation", &cuda_force_result_t::cone_violation)
      .def_ro("state", &cuda_force_result_t::state)
      .def_ro("contact_multipliers", &cuda_force_result_t::contact_multipliers)
      .def_ro("net_wrenches", &cuda_force_result_t::net_wrenches);
  nb::class_<CudaForceSolver>(module, "CudaForceSolver")
      .def(nb::init<cuda_capacity_t, int>(), nb::arg("capacity"), nb::arg("device") = 0)
      .def_prop_ro("allocated_bytes", &CudaForceSolver::allocated_bytes)
      .def(
          "solve",
          [](CudaForceSolver &self, std::vector<cuda_force_problem_t> const &problems) {
            return self.solve(problems);
          },
          nb::arg("problems"), nb::call_guard<nb::gil_scoped_release>());
}
} // namespace stacking_core::python
#endif
