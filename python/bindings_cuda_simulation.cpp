#include "bindings_common.hpp"
#ifdef STACKING_CORE_ENABLE_CUDA
#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>
#include <stacking_core/simulation/cuda_constraint_solver.hpp>
namespace stacking_core::python {
void bind_cuda_simulation(nb::module_ &module) {
  nb::class_<cuda_constraint_node_t>(module, "CudaConstraintNode")
      .def(nb::init<>())
      .def_rw("mass", &cuda_constraint_node_t::mass)
      .def_rw("momentum", &cuda_constraint_node_t::momentum);
  nb::class_<cuda_constraint_contact_t>(module, "CudaConstraintContact")
      .def(nb::init<>())
      .def_rw("first", &cuda_constraint_contact_t::first)
      .def_rw("second", &cuda_constraint_contact_t::second)
      .def_rw("jac", &cuda_constraint_contact_t::jac)
      .def_rw("error", &cuda_constraint_contact_t::error)
      .def_rw("friction", &cuda_constraint_contact_t::friction);
  nb::class_<cuda_constraint_state_t>(module, "CudaConstraintState")
      .def(nb::init<>())
      .def_rw("impulse", &cuda_constraint_state_t::impulse)
      .def_rw("auxiliary", &cuda_constraint_state_t::auxiliary);
  nb::class_<cuda_constraint_problem_t>(module, "CudaConstraintProblem")
      .def(nb::init<>())
      .def_rw("request_id", &cuda_constraint_problem_t::request_id)
      .def_rw("nodes", &cuda_constraint_problem_t::nodes)
      .def_rw("contacts", &cuda_constraint_problem_t::contacts)
      .def_rw("config", &cuda_constraint_problem_t::config)
      .def_rw("dynamics_scale", &cuda_constraint_problem_t::dynamics_scale)
      .def_rw("warm_start", &cuda_constraint_problem_t::warm_start)
      .def_rw("warm_beta", &cuda_constraint_problem_t::warm_beta);
  nb::enum_<cuda_constraint_status_e>(module, "CudaConstraintStatus")
      .value("converged", cuda_constraint_status_e::converged)
      .value("iteration_limit", cuda_constraint_status_e::iteration_limit)
      .value("stagnated", cuda_constraint_status_e::stagnated)
      .value("numerical_failure", cuda_constraint_status_e::numerical_failure)
      .value("invalid_job", cuda_constraint_status_e::invalid_job);
  nb::class_<cuda_constraint_result_t>(module, "CudaConstraintResult")
      .def_ro("job", &cuda_constraint_result_t::job)
      .def_ro("status", &cuda_constraint_result_t::status)
      .def_ro("solver", &cuda_constraint_result_t::solver)
      .def_ro("beta", &cuda_constraint_result_t::beta)
      .def_ro("beta_updates", &cuda_constraint_result_t::beta_updates)
      .def_ro("velocities", &cuda_constraint_result_t::velocities)
      .def_ro("impulses", &cuda_constraint_result_t::impulses)
      .def_ro("row_scales", &cuda_constraint_result_t::row_scales)
      .def_ro("state", &cuda_constraint_result_t::state);
  nb::class_<CudaConstraintSolver>(module, "CudaConstraintSolver")
      .def(nb::init<cuda_capacity_t, int>(), nb::arg("capacity"),
           nb::arg("device") = 0)
      .def_prop_ro("allocated_bytes", &CudaConstraintSolver::allocated_bytes)
      .def(
          "solve",
          [](CudaConstraintSolver &self,
             std::vector<cuda_constraint_problem_t> const &problems) {
            return self.solve(problems);
          },
          nb::arg("problems"), nb::call_guard<nb::gil_scoped_release>());
}
} // namespace stacking_core::python
#endif
