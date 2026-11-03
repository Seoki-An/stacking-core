#include "bindings_common.hpp"
#ifdef STACKING_CORE_ENABLE_CUDA
#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>
#include <stacking_core/simulation/cuda_constraint_solver.hpp>
#include <stacking_core/simulation/cuda_simulator.hpp>
namespace stacking_core::python {
void bind_cuda_simulation(nb::module_ &module) {
  nb::class_<cuda_robustness_stopping_t>(module, "CudaRobustnessStopping")
      .def(nb::init<>())
      .def_rw("min_time", &cuda_robustness_stopping_t::min_time)
      .def_rw("max_time", &cuda_robustness_stopping_t::max_time);
  nb::class_<cuda_excursion_stopping_t>(module, "CudaExcursionStopping")
      .def(nb::init<>())
      .def_rw("limit", &cuda_excursion_stopping_t::limit)
      .def_rw("rotation_weight", &cuda_excursion_stopping_t::rotation_weight);
  nb::class_<cuda_simulation_phase_t>(module, "CudaSimulationPhase")
      .def(nb::init<>())
      .def_rw("dt", &cuda_simulation_phase_t::dt)
      .def_rw("steps", &cuda_simulation_phase_t::steps)
      .def_rw("external_force_steps", &cuda_simulation_phase_t::external_force_steps)
      .def_prop_rw("external_forces",
          [](cuda_simulation_phase_t const& p) {
            std::map<std::uint64_t, Vector3> out;
            for (auto const& [id, force] : p.external_forces) out[id.value()] = force;
            return out;
          },
          [](cuda_simulation_phase_t& p, std::map<std::uint64_t, Vector3> const& forces) {
            p.external_forces.clear();
            for (auto const& [id, force] : forces) p.external_forces[EntityId{id}] = force;
          })
      .def_rw("reset_motion", &cuda_simulation_phase_t::reset_motion)
      .def_rw("continue_previous", &cuda_simulation_phase_t::continue_previous)
      .def_rw("max_total_steps", &cuda_simulation_phase_t::max_total_steps)
      .def_rw("min_steps", &cuda_simulation_phase_t::min_steps)
      .def_rw("quiet_steps", &cuda_simulation_phase_t::quiet_steps)
      .def_rw("energy_threshold", &cuda_simulation_phase_t::energy_threshold)
      .def_rw("motion_limit", &cuda_simulation_phase_t::motion_limit)
      .def_rw("sample_stride", &cuda_simulation_phase_t::sample_stride)
      .def_rw("robustness", &cuda_simulation_phase_t::robustness)
      .def_rw("excursion", &cuda_simulation_phase_t::excursion)
      .def_rw("stop_if_quiet_impossible", &cuda_simulation_phase_t::stop_if_quiet_impossible)
      .def_prop_rw(
          "sampled_entities",
          [](cuda_simulation_phase_t const &p) -> nb::object {
            return p.sampled_entities ? nb::cast(python_entity_ids(*p.sampled_entities))
                                      : nb::none();
          },
          [](cuda_simulation_phase_t &p,
             std::optional<std::vector<std::uint64_t>> const &ids) {
            p.sampled_entities = ids ? std::optional{entity_ids(*ids)} : std::nullopt;
          })
      .def_prop_rw(
          "mobility",
          [](cuda_simulation_phase_t const &p) {
            std::map<std::uint64_t, mobility_e> out;
            for (auto const &[id, role] : p.mobility)
              out[id.value()] = role;
            return out;
          },
          [](cuda_simulation_phase_t &p,
             std::map<std::uint64_t, mobility_e> const &roles) {
            p.mobility.clear();
            for (auto const &[id, role] : roles)
              p.mobility[EntityId{id}] = role;
          })
      .def_prop_rw(
          "monitored",
          [](cuda_simulation_phase_t const &p) {
            return python_entity_ids(p.monitored);
          },
          [](cuda_simulation_phase_t &p,
             std::vector<std::uint64_t> const &ids) {
            p.monitored = entity_ids(ids);
          });
  nb::class_<cuda_simulation_problem_t>(module, "CudaSimulationProblem")
      .def(nb::init<>())
      .def_rw("request_id", &cuda_simulation_problem_t::request_id)
      .def_rw("config", &cuda_simulation_problem_t::config)
      .def_rw("phases", &cuda_simulation_problem_t::phases)
      .def_prop_rw(
          "scene",
          [](cuda_simulation_problem_t const &p) -> nb::object {
            return p.scene ? nb::cast(python_scene_snapshot_t{p.scene})
                           : nb::none();
          },
          [](cuda_simulation_problem_t &p, python_scene_snapshot_t const &s) {
            p.scene = s.value;
          });
  nb::enum_<cuda_simulation_status_e>(module, "CudaSimulationStatus")
      .value("complete", cuda_simulation_status_e::complete)
      .value("quiet", cuda_simulation_status_e::quiet)
      .value("motion_limit", cuda_simulation_status_e::motion_limit)
      .value("capacity_overflow", cuda_simulation_status_e::capacity_overflow)
      .value("geometry_failure", cuda_simulation_status_e::geometry_failure)
      .value("numerical_failure", cuda_simulation_status_e::numerical_failure)
      .value("invalid_job", cuda_simulation_status_e::invalid_job)
      .value("excursion_limit", cuda_simulation_status_e::excursion_limit)
      .value("quiet_impossible", cuda_simulation_status_e::quiet_impossible);
  nb::class_<cuda_simulation_phase_result_t>(module,
                                             "CudaSimulationPhaseResult")
      .def_ro("status", &cuda_simulation_phase_result_t::status)
      .def_ro("steps", &cuda_simulation_phase_result_t::steps)
      .def_ro("quiet_steps", &cuda_simulation_phase_result_t::quiet_steps)
      .def_ro("settled_steps", &cuda_simulation_phase_result_t::settled_steps)
      .def_ro("max_energy", &cuda_simulation_phase_result_t::max_energy)
      .def_ro("max_motion_integral",
              &cuda_simulation_phase_result_t::max_motion_integral)
      .def_ro("solver", &cuda_simulation_phase_result_t::solver)
      .def_ro("unconverged_steps",
              &cuda_simulation_phase_result_t::unconverged_steps)
      .def_prop_ro("motion_integrals",
                   [](cuda_simulation_phase_result_t const &p) {
                     std::map<std::uint64_t, double> out;
                     for (auto const &[id, value] : p.motion_integrals)
                       out[id.value()] = value;
                     return out;
                   });
  nb::class_<cuda_simulation_sample_t>(module, "CudaSimulationSample")
      .def_ro("phase", &cuda_simulation_sample_t::phase)
      .def_ro("step", &cuda_simulation_sample_t::step)
      .def_ro("time", &cuda_simulation_sample_t::time)
      .def_prop_ro("snapshot", [](cuda_simulation_sample_t const &s) {
        return python_scene_snapshot_t{s.snapshot()};
      });
  nb::class_<cuda_simulation_geometry_failure_t>(
      module, "CudaSimulationGeometryFailure")
      .def_ro("phase", &cuda_simulation_geometry_failure_t::phase)
      .def_ro("step", &cuda_simulation_geometry_failure_t::step)
      .def_ro("direction_query",
              &cuda_simulation_geometry_failure_t::direction_query)
      .def_ro("query", &cuda_simulation_geometry_failure_t::query)
      .def_ro("pose_first", &cuda_simulation_geometry_failure_t::pose_first)
      .def_ro("pose_second", &cuda_simulation_geometry_failure_t::pose_second)
      .def_prop_ro(
          "pair",
          [](cuda_simulation_geometry_failure_t const &f) {
            return std::array<std::uint64_t, 4>{
                f.pair.first.entity.value(), f.pair.first.geometry.value(),
                f.pair.second.entity.value(), f.pair.second.geometry.value()};
          })
      .def_prop_ro("snapshot", [](cuda_simulation_geometry_failure_t const &f) {
        return python_scene_snapshot_t{f.snapshot};
      });
  nb::class_<cuda_simulation_result_t>(module, "CudaSimulationResult")
      .def_ro("job", &cuda_simulation_result_t::job)
      .def_ro("status", &cuda_simulation_result_t::status)
      .def_ro("phases", &cuda_simulation_result_t::phases)
      .def_ro("samples", &cuda_simulation_result_t::samples)
      .def_prop_ro("sample_count", [](cuda_simulation_result_t const &r) { return r.samples.size(); })
      .def_prop_ro("sample_times", [](cuda_simulation_result_t const &r) {
        Eigen::VectorXd times(r.samples.size());
        for (std::size_t i = 0; i < r.samples.size(); ++i)
          times[i] = r.samples[i].time;
        return times;
      })
      .def("sample_poses", [](cuda_simulation_result_t const &r, std::uint64_t id) {
        return r.sample_poses(EntityId{id});
      }, nb::arg("entity_id"), nb::call_guard<nb::gil_scoped_release>())
      .def_ro("geometry_failure", &cuda_simulation_result_t::geometry_failure)
      .def_prop_ro("snapshot",
                   [](cuda_simulation_result_t const &r) -> nb::object {
                     return r.snapshot
                                ? nb::cast(python_scene_snapshot_t{r.snapshot})
                                : nb::none();
                   })
      .def_prop_ro("contacts", [](cuda_simulation_result_t const &r) {
        nb::list out;
        for (auto const &c : r.contacts)
          out.append(contact_dict(c));
        return out;
      });
  nb::class_<CudaSimulator>(module, "CudaSimulator")
      .def(nb::init<cuda_capacity_t, int>(), nb::arg("capacity"),
           nb::arg("device") = 0)
      .def(
          "run",
          [](CudaSimulator &self,
             std::vector<cuda_simulation_problem_t> const &p) {
            return self.run(p);
          },
          nb::arg("problems"), nb::call_guard<nb::gil_scoped_release>());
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
