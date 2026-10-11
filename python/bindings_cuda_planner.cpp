#include "bindings_common.hpp"
#ifdef STACKING_CORE_ENABLE_CUDA
#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>
#include <stacking_core/planner/cuda_grasp_force.hpp>
#include <stacking_core/planner/cuda_grasp_refiner.hpp>
#include <stacking_core/planner/cuda_motion_solver.hpp>
#include <stacking_core/planner/pick_place.hpp>
#include <nanobind/stl/variant.h>

namespace stacking_core::python {
void bind_cuda_planner(nb::module_ &module) {
  nb::class_<cuda_grasp_force_contact_t>(module, "CudaGraspForceContact")
      .def(nb::new_([](Vector3 point, Vector3 normal, Scalar gap) {
             return cuda_grasp_force_contact_t{
                 .point = point, .normal = normal, .gap = gap};
           }),
           nb::arg("point"), nb::arg("normal"), nb::arg("gap") = 0.0)
      .def_rw("point", &cuda_grasp_force_contact_t::point)
      .def_rw("normal", &cuda_grasp_force_contact_t::normal)
      .def_rw("gap", &cuda_grasp_force_contact_t::gap);
  nb::class_<cuda_grasp_force_problem_t>(module, "CudaGraspForceProblem")
      .def(nb::new_([](Vector3 center,
                       std::vector<cuda_grasp_force_contact_t> contacts,
                       std::vector<cuda_grasp_force_state_t> warm_start) {
             return cuda_grasp_force_problem_t{
                 .center = center,
                 .contacts = std::move(contacts),
                 .warm_start = std::move(warm_start)};
           }),
           nb::arg("center"), nb::arg("contacts"),
           nb::arg("warm_start") = std::vector<cuda_grasp_force_state_t>{})
      .def_rw("center", &cuda_grasp_force_problem_t::center)
      .def_rw("contacts", &cuda_grasp_force_problem_t::contacts)
      .def_rw("warm_start", &cuda_grasp_force_problem_t::warm_start);
  nb::class_<cuda_grasp_force_result_t>(module, "CudaGraspForceResult")
      .def_ro("forces", &cuda_grasp_force_result_t::forces)
      .def_ro("state", &cuda_grasp_force_result_t::state)
      .def_ro("value", &cuda_grasp_force_result_t::value)
      .def_ro("iters", &cuda_grasp_force_result_t::iters)
      .def_ro("converged", &cuda_grasp_force_result_t::converged);
  nb::class_<CudaGraspForceSolver>(module, "CudaGraspForceSolver")
      .def(nb::init<int>(), nb::arg("device") = 0)
      .def(
          "solve",
          [](CudaGraspForceSolver &solver,
             std::vector<cuda_grasp_force_problem_t> const &problems,
             grasp_force_config_t const &config) {
            return solver.solve(problems, config);
          },
          nb::arg("problems"), nb::arg("config"),
          nb::call_guard<nb::gil_scoped_release>());
  nb::class_<cuda_grasp_refinement_profile_t>(module, "CudaGraspRefinementProfile")
      .def_ro("rounds", &cuda_grasp_refinement_profile_t::rounds)
      .def_ro("setup_seconds", &cuda_grasp_refinement_profile_t::setup_seconds)
      .def_ro("device_seconds", &cuda_grasp_refinement_profile_t::device_seconds)
      .def_ro("validation_seconds", &cuda_grasp_refinement_profile_t::validation_seconds);
  nb::class_<cuda_grasp_refinement_item_t>(module, "CudaGraspRefinementItem")
      .def(nb::new_([](grasp_sampling_problem_t problem, std::vector<grasp_t> seeds) {
             return cuda_grasp_refinement_item_t{.problem = std::move(problem),
                                                 .seeds = std::move(seeds)};
           }),
           nb::arg("problem"), nb::arg("seeds"))
      .def_rw("problem", &cuda_grasp_refinement_item_t::problem)
      .def_rw("seeds", &cuda_grasp_refinement_item_t::seeds);
  nb::class_<CudaGraspRefiner>(module, "CudaGraspRefiner")
      .def(nb::init<int>(), nb::arg("device") = 0)
      .def(
          "refine",
          [](CudaGraspRefiner &refiner, std::vector<cuda_grasp_refinement_item_t> const &items,
             grasp_generation_config_t const &config) {
            return refiner.refine(items, config);
          },
          nb::arg("items"), nb::arg("config"), nb::call_guard<nb::gil_scoped_release>())
      .def(
          "refine_profiled",
          [](CudaGraspRefiner &refiner, std::vector<cuda_grasp_refinement_item_t> const &items,
             grasp_generation_config_t const &config) {
            cuda_grasp_refinement_profile_t profile;
            auto results = refiner.refine(items, config, &profile);
            return std::pair{std::move(results), profile};
          },
          nb::arg("items"), nb::arg("config"), nb::call_guard<nb::gil_scoped_release>());
  nb::class_<cuda_motion_profile_t>(module, "CudaMotionProfile")
      .def_ro("waves", &cuda_motion_profile_t::waves)
      .def_ro("rounds", &cuda_motion_profile_t::rounds)
      .def_ro("fallback_segments", &cuda_motion_profile_t::fallback_segments)
      .def_ro("cpu_calls", &cuda_motion_profile_t::cpu_calls)
      .def_ro("host_seconds", &cuda_motion_profile_t::host_seconds)
      .def_ro("device_seconds", &cuda_motion_profile_t::device_seconds)
      .def_ro("call_seconds", &cuda_motion_profile_t::call_seconds)
      .def_ro("segment_seconds", &cuda_motion_profile_t::segment_seconds)
      .def_ro("upload_seconds", &cuda_motion_profile_t::upload_seconds)
      .def_ro("finish_seconds", &cuda_motion_profile_t::finish_seconds);
  nb::class_<CudaMotionSolver>(module, "CudaMotionSolver")
      .def(nb::init<int>(), nb::arg("device") = 0)
      .def(
          "solve_profiled",
          [](CudaMotionSolver &solver, std::vector<motion_request_t> const &requests) {
            cuda_motion_profile_t profile;
            auto results = solver.solve(requests, &profile);
            return std::pair{std::move(results), profile};
          },
          nb::arg("requests"), nb::call_guard<nb::gil_scoped_release>())
      .def(
          "solve",
          [](CudaMotionSolver &solver, std::vector<motion_request_t> const &requests) {
            return solver.solve(requests);
          },
          nb::arg("requests"), nb::call_guard<nb::gil_scoped_release>());
  nb::class_<CudaMotionBatcher>(module, "CudaMotionBatcher")
      .def(nb::init<int>(), nb::arg("device") = 0)
      .def("solve", &CudaMotionBatcher::solve, nb::arg("request"),
           nb::call_guard<nb::gil_scoped_release>());
  module.def(
      "configure_cuda_pick_place",
      [](pick_place_config_t &config, int device) {
        motion_batch_solver_t const motion = make_cuda_motion_batch_solver(device);
        cuda_grasp_solvers_t const grasp = make_cuda_grasp_solvers(device);
        config.direct.grasp_sampling.seed_batch_solver = grasp.seeds;
        config.direct.grasp_simulation_batch_solver = grasp.simulation;
        config.direct.joint_grasp_batch_solver = grasp.joint;
        config.direct.motion_batch_solver = motion;
        config.regrasp.joint_grasp_batch_solver = grasp.joint;
        config.regrasp.motion_batch_solver = motion;
      },
      nb::arg("config"), nb::arg("device") = 0,
      "Plans on one GPU: direct and regrasp planning run their batched "
      "algorithms, with grasp seed refinement, grasp simulations, "
      "grasp-recovery joint grasps and motion calls as GPU batches.");
}
} // namespace stacking_core::python
#endif
