#include "bindings_common.hpp"

#include <stacking_core/sceneid.hpp>
#ifdef STACKING_CORE_ENABLE_CUDA
#include <stacking_core/sceneid/cuda.hpp>
#endif

#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace stacking_core::python {
namespace {

Matrix3X points_from_array(array_t const& value, char const* name) {
  if (value.ndim() != 2 || value.shape(1) != 3 || value.shape(0) == 0) {
    throw std::invalid_argument(std::string(name) + " must have shape (N, 3)");
  }
  Matrix3X points(3, static_cast<Eigen::Index>(value.shape(0)));
  Scalar const* data = value.data();
  for (Eigen::Index i = 0; i < points.cols(); ++i) {
    points.col(i) = Vector3 {
      data[3 * i], data[3 * i + 1], data[3 * i + 2],
    };
  }
  return points;
}

std::vector<pose_t> poses_from_object(
  nb::object const& value,
  std::size_t stone_count) {
  if (value.is_none()) {
    return {};
  }
  array_t const array = nb::cast<array_t>(value);
  if (array.ndim() != 2 || array.shape(0) != stone_count ||
      array.shape(1) != 7) {
    throw std::invalid_argument("sceneid poses must have shape (stone_count, 7)");
  }
  std::vector<pose_t> poses;
  poses.reserve(stone_count);
  Scalar const* data = array.data();
  for (std::size_t i = 0; i < stone_count; ++i) {
    Scalar const* p = data + 7 * i;
    poses.emplace_back(
      Vector3 {p[0], p[1], p[2]},
      Quaternion {p[6], p[3], p[4], p[5]});
  }
  return poses;
}

nb::list pose_list(std::vector<pose_t> const& poses) {
  nb::list out;
  for (pose_t const& pose : poses) {
    out.append(nb::cast(pose_vector(pose)));
  }
  return out;
}

} // namespace

void bind_sceneid(nb::module_& module) {
  nb::class_<sceneid_surface_t>(module, "SceneIdSurface")
    .def(nb::new_([](array_t const& points, nb::object const& body_from_surface) {
      auto surface = std::make_shared<sceneid_surface_t>();
      surface->points_surface = points_from_array(points, "surface points");
      if (!body_from_surface.is_none()) {
        surface->body_from_surface = pose_from_array(
          nb::cast<array_t>(body_from_surface), "body_from_surface");
      }
      return surface;
    }), nb::arg("points"), nb::arg("body_from_surface") = nb::none())
    .def_prop_ro("sample_count", [](sceneid_surface_t const& surface) {
      return surface.points_surface.cols();
    });

  nb::class_<sceneid_stone_t>(module, "SceneIdStone")
    .def(nb::new_([](std::uint64_t entity_id,
                     std::shared_ptr<sceneid_surface_t> surface,
                     std::optional<Scalar> translation_sigma,
                     std::optional<Scalar> rotation_sigma) {
      return sceneid_stone_t {
        .entity = EntityId {entity_id},
        .surface = std::move(surface),
        .translation_sigma = translation_sigma,
        .rotation_sigma = rotation_sigma,
      };
    }), nb::arg("entity_id"), nb::arg("surface"),
        nb::arg("translation_sigma") = nb::none(),
        nb::arg("rotation_sigma") = nb::none())
    .def_prop_ro("entity_id", [](sceneid_stone_t const& stone) {
      return stone.entity.value();
    });

  nb::class_<contact_force_config_t>(module, "SceneIdForceSolverConfig")
    .def(nb::init<>())
    .def_rw("max_iters", &contact_force_config_t::max_iters)
    .def_rw("tol_abs", &contact_force_config_t::tol_abs)
    .def_rw("tol_rel", &contact_force_config_t::tol_rel)
    .def_rw("beta_consensus", &contact_force_config_t::beta_consensus)
    .def_rw("beta_contact", &contact_force_config_t::beta_contact)
    .def_rw("beta_update_interval",
            &contact_force_config_t::beta_update_interval);

  nb::class_<sceneid_config_t>(module, "SceneIdConfig")
    .def(nb::init<>())
    .def_rw("verbose", &sceneid_config_t::verbose)
    .def_rw("translation_sigma", &sceneid_config_t::translation_sigma)
    .def_rw("rotation_sigma", &sceneid_config_t::rotation_sigma)
    .def_rw("occluded_translation_sigma",
            &sceneid_config_t::occluded_translation_sigma)
    .def_rw("occluded_rotation_sigma",
            &sceneid_config_t::occluded_rotation_sigma)
    .def_rw("scan_sigma", &sceneid_config_t::scan_sigma)
    .def_rw("huber_delta", &sceneid_config_t::huber_delta)
    .def_rw("outlier_cutoff", &sceneid_config_t::outlier_cutoff)
    .def_rw("reference_scan_points", &sceneid_config_t::reference_scan_points)
    .def_rw("penetration_tolerance", &sceneid_config_t::penetration_tolerance)
    .def_rw("pose_length_scale", &sceneid_config_t::pose_length_scale)
    .def_rw("icp_trust_radius", &sceneid_config_t::icp_trust_radius)
    .def_rw("icp_stationarity_tolerance",
            &sceneid_config_t::icp_stationarity_tolerance)
    .def_rw("icp_max_iterations", &sceneid_config_t::icp_max_iterations)
    .def_rw("gravity", &sceneid_config_t::gravity)
    .def_rw("equilibrium_weight", &sceneid_config_t::equilibrium_weight)
    .def_rw("complementarity_weight",
            &sceneid_config_t::complementarity_weight)
    .def_rw("force_regularization",
            &sceneid_config_t::force_regularization)
    .def_rw("contact_band", &sceneid_config_t::contact_band)
    .def_rw("complementarity_gap", &sceneid_config_t::complementarity_gap)
    .def_rw("physical_trust_radius",
            &sceneid_config_t::physical_trust_radius)
    .def_rw("physical_stationarity_tolerance",
            &sceneid_config_t::physical_stationarity_tolerance)
    .def_rw("physical_max_iterations",
            &sceneid_config_t::physical_max_iterations)
    .def_rw("force_solver", &sceneid_config_t::force_solver)
    .def_rw("consensus_max_iterations",
            &sceneid_config_t::consensus_max_iterations)
    .def_rw("consensus_primal_tolerance",
            &sceneid_config_t::consensus_primal_tolerance)
    .def_rw("consensus_dual_tolerance",
            &sceneid_config_t::consensus_dual_tolerance)
    .def_rw("min_placed_inliers", &sceneid_config_t::min_placed_inliers)
    .def_rw("min_placed_information",
            &sceneid_config_t::min_placed_information)
    .def_rw("max_placed_rmse_sigma",
            &sceneid_config_t::max_placed_rmse_sigma)
    .def_rw("max_mean_scan_cost", &sceneid_config_t::max_mean_scan_cost);

  nb::class_<sceneid_problem_t>(module, "SceneIdProblem")
    .def(nb::new_([](SceneView scene,
                     std::uint64_t observation_frame,
                     array_t const& observation,
                     std::uint64_t ground_entity,
                     std::uint64_t ground_geometry,
                     std::uint64_t placed,
                     std::vector<sceneid_stone_t> stones) {
      return sceneid_problem_t {
        .scene = std::move(scene),
        .observation = sceneid_observation_t {
          .frame = FrameId {observation_frame},
          .points = points_from_array(observation, "observation"),
        },
        .ground = {EntityId {ground_entity}, GeometryId {ground_geometry}},
        .placed = EntityId {placed},
        .stones = std::move(stones),
      };
    }), nb::arg("scene"), nb::arg("observation_frame"),
        nb::arg("observation"), nb::arg("ground_entity"),
        nb::arg("ground_geometry"), nb::arg("placed"), nb::arg("stones"));

  nb::class_<sceneid_scan_match_t>(module, "SceneIdScanMatch")
    .def_prop_ro("entity_id", [](sceneid_scan_match_t const& match) -> nb::object {
      if (!match.entity.valid()) {
        return nb::none();
      }
      return nb::int_(match.entity.value());
    })
    .def_prop_ro("sample_index", [](sceneid_scan_match_t const& match) -> nb::object {
      if (!match.entity.valid()) {
        return nb::none();
      }
      return nb::int_(match.sample_index);
    })
    .def_ro("distance", &sceneid_scan_match_t::distance);

  nb::class_<sceneid_stone_fit_t>(module, "SceneIdStoneFit")
    .def_prop_ro("entity_id", [](sceneid_stone_fit_t const& fit) {
      return fit.entity.value();
    })
    .def_ro("inliers", &sceneid_stone_fit_t::inliers)
    .def_ro("rmse", &sceneid_stone_fit_t::rmse);

  nb::class_<sceneid_scan_evaluation_t>(module, "SceneIdScanEvaluation")
    .def_ro("loss", &sceneid_scan_evaluation_t::loss)
    .def_ro("matches", &sceneid_scan_evaluation_t::matches)
    .def_ro("stones", &sceneid_scan_evaluation_t::stones);

  nb::class_<sceneid_gap_evaluation_t>(module, "SceneIdGapEvaluation")
    .def_ro("nonpenetrating", &sceneid_gap_evaluation_t::nonpenetrating)
    .def_ro("worst_gap", &sceneid_gap_evaluation_t::worst_gap)
    .def_ro("contacts", &sceneid_gap_evaluation_t::contacts);

  nb::class_<sceneid_evaluation_t>(module, "SceneIdEvaluation")
    .def_ro("scan", &sceneid_evaluation_t::scan)
    .def_ro("gaps", &sceneid_evaluation_t::gaps);

  nb::enum_<sceneid_icp_status_e>(module, "SceneIdIcpStatus")
    .value("CONVERGED", sceneid_icp_status_e::converged)
    .value("STAGNATED", sceneid_icp_status_e::stagnated)
    .value("ITERATION_LIMIT", sceneid_icp_status_e::iteration_limit)
    .value("NUMERICAL_FAILURE", sceneid_icp_status_e::numerical_failure);
  nb::enum_<sceneid_physical_status_e>(module, "SceneIdPhysicalStatus")
    .value("CONVERGED", sceneid_physical_status_e::converged)
    .value("INFEASIBLE", sceneid_physical_status_e::infeasible)
    .value("STAGNATED", sceneid_physical_status_e::stagnated)
    .value("FORCE_FAILURE", sceneid_physical_status_e::force_failure)
    .value("ITERATION_LIMIT", sceneid_physical_status_e::iteration_limit)
    .value("NUMERICAL_FAILURE", sceneid_physical_status_e::numerical_failure);
  nb::enum_<sceneid_status_e>(module, "SceneIdStatus")
    .value("IDENTIFIED", sceneid_status_e::identified)
    .value("ICP_READY", sceneid_status_e::icp_ready)
    .value("PHYSICAL_READY", sceneid_status_e::physical_ready)
    .value("INVALID_PROBLEM", sceneid_status_e::invalid_problem)
    .value("INSUFFICIENT_OBSERVATION",
           sceneid_status_e::insufficient_observation)
    .value("PHYSICALLY_INFEASIBLE", sceneid_status_e::physically_infeasible)
    .value("POOR_FIT", sceneid_status_e::poor_fit)
    .value("ICP_STAGNATED", sceneid_status_e::icp_stagnated)
    .value("PHYSICAL_STAGNATED", sceneid_status_e::physical_stagnated)
    .value("ITERATION_LIMIT", sceneid_status_e::iteration_limit)
    .value("NUMERICAL_FAILURE", sceneid_status_e::numerical_failure);
  nb::class_<sceneid_icp_prox_result_t>(module, "SceneIdIcpProxResult")
    .def_ro("status", &sceneid_icp_prox_result_t::status)
    .def_prop_ro("poses", [](sceneid_icp_prox_result_t const& value) {
      return pose_list(value.poses);
    })
    .def_ro("scan", &sceneid_icp_prox_result_t::scan)
    .def_ro("objective", &sceneid_icp_prox_result_t::objective)
    .def_ro("stationarity", &sceneid_icp_prox_result_t::stationarity)
    .def_ro("step_norm", &sceneid_icp_prox_result_t::step_norm)
    .def_ro("iterations", &sceneid_icp_prox_result_t::iterations)
    .def_ro("accepted_steps", &sceneid_icp_prox_result_t::accepted_steps)
    .def_ro("ambiguous_matches", &sceneid_icp_prox_result_t::ambiguous_matches);
  nb::class_<contact_force_stats_t>(module, "SceneIdForceSolverStats")
    .def_ro("iters", &contact_force_stats_t::iters)
    .def_ro("converged", &contact_force_stats_t::converged)
    .def_ro("primal_residual", &contact_force_stats_t::primal_residual)
    .def_ro("dual_residual", &contact_force_stats_t::dual_residual);
  nb::class_<sceneid_force_contact_t>(module, "SceneIdForceContact")
    .def_ro("pair", &sceneid_force_contact_t::pair)
    .def_ro("gap", &sceneid_force_contact_t::gap)
    .def_ro("activity", &sceneid_force_contact_t::activity)
    .def_ro("force", &sceneid_force_contact_t::force);
  nb::class_<sceneid_physical_prox_result_t>(module, "SceneIdPhysicalProxResult")
    .def_ro("status", &sceneid_physical_prox_result_t::status)
    .def_prop_ro("poses", [](sceneid_physical_prox_result_t const& value) {
      return pose_list(value.poses);
    })
    .def_ro("gaps", &sceneid_physical_prox_result_t::gaps)
    .def_ro("contact_forces", &sceneid_physical_prox_result_t::contact_forces)
    .def_ro("net_wrench", &sceneid_physical_prox_result_t::net_wrench)
    .def_ro("force_solver", &sceneid_physical_prox_result_t::force_solver)
    .def_ro("prior_cost", &sceneid_physical_prox_result_t::prior_cost)
    .def_ro("force_cost", &sceneid_physical_prox_result_t::force_cost)
    .def_ro("objective", &sceneid_physical_prox_result_t::objective)
    .def_ro("stationarity", &sceneid_physical_prox_result_t::stationarity)
    .def_ro("step_norm", &sceneid_physical_prox_result_t::step_norm)
    .def_ro("restoration_iterations",
            &sceneid_physical_prox_result_t::restoration_iterations)
    .def_ro("iterations", &sceneid_physical_prox_result_t::iterations)
    .def_ro("accepted_steps", &sceneid_physical_prox_result_t::accepted_steps);
  nb::class_<sceneid_consensus_t>(module, "SceneIdConsensus")
    .def_ro("iterations", &sceneid_consensus_t::iterations)
    .def_ro("primal_residual", &sceneid_consensus_t::primal_residual)
    .def_ro("dual_residual", &sceneid_consensus_t::dual_residual)
    .def_ro("multiplier", &sceneid_consensus_t::multiplier)
    .def_ro("penalty", &sceneid_consensus_t::penalty)
    .def_ro("converged", &sceneid_consensus_t::converged);
  nb::class_<sceneid_evidence_t>(module, "SceneIdEvidence")
    .def_prop_ro("entity_id", [](sceneid_evidence_t const& value) {
      return value.entity.value();
    })
    .def_ro("inliers", &sceneid_evidence_t::inliers)
    .def_ro("rmse", &sceneid_evidence_t::rmse)
    .def_ro("min_information", &sceneid_evidence_t::min_information)
    .def_ro("initial_coverage", &sceneid_evidence_t::initial_coverage)
    .def_ro("translation_change", &sceneid_evidence_t::translation_change)
    .def_ro("rotation_change", &sceneid_evidence_t::rotation_change)
    .def_ro("prior_carried", &sceneid_evidence_t::prior_carried)
    .def_ro("occluded", &sceneid_evidence_t::occluded);
  nb::class_<sceneid_result_t>(module, "SceneIdResult")
    .def_ro("status", &sceneid_result_t::status)
    .def_prop_ro("entity_ids", [](sceneid_result_t const& value) {
      std::vector<std::uint64_t> ids;
      ids.reserve(value.entities.size());
      for (EntityId id : value.entities) ids.push_back(id.value());
      return ids;
    })
    .def_prop_ro("proposed_poses", [](sceneid_result_t const& value) {
      return pose_list(value.proposed_poses);
    })
    .def_ro("proposed_scan", &sceneid_result_t::proposed_scan)
    .def_ro("icp", &sceneid_result_t::icp)
    .def_ro("physical", &sceneid_result_t::physical)
    .def_ro("gap_screen", &sceneid_result_t::gap_screen)
    .def_ro("consensus", &sceneid_result_t::consensus)
    .def_ro("evidence", &sceneid_result_t::evidence)
    .def_ro("placed_evidence", &sceneid_result_t::placed_evidence)
    .def_ro("max_normalized_wrench",
            &sceneid_result_t::max_normalized_wrench)
    .def_ro("max_separated_force", &sceneid_result_t::max_separated_force)
    .def_ro("support_warning", &sceneid_result_t::support_warning)
    .def_prop_ro("snapshot", [](sceneid_result_t const& value) -> nb::object {
      if (!value.snapshot) return nb::none();
      return nb::cast(python_scene_snapshot_t {.value = value.snapshot});
    });
  nb::class_<SceneIdentifier>(module, "SceneIdentifier")
    .def(nb::init<sceneid_config_t>(), nb::arg("config"))
    .def("solve", [](SceneIdentifier const& solver,
                      sceneid_problem_t const& problem) {
      return solver.solve(problem);
    }, nb::arg("problem"));

  module.def("sceneid_tabletop_config", &sceneid_tabletop_config);
  module.def("sceneid_excavator_config", &sceneid_excavator_config);

  module.def("evaluate_sceneid", [](sceneid_problem_t const& problem,
                                     sceneid_config_t const& config,
                                     nb::object const& poses) {
    std::vector<pose_t> const values =
      poses_from_object(poses, problem.stones.size());
    return evaluate_sceneid(problem, config, values);
  }, nb::arg("problem"), nb::arg("config"), nb::arg("poses") = nb::none());

  module.def("evaluate_sceneid_scan", [](
    sceneid_problem_t const& problem,
    sceneid_config_t const& config,
    nb::object const& poses) {
    std::vector<pose_t> const values =
      poses_from_object(poses, problem.stones.size());
    return evaluate_sceneid_scan(problem, config, values);
  }, nb::arg("problem"), nb::arg("config"), nb::arg("poses") = nb::none());

#ifdef STACKING_CORE_ENABLE_CUDA
  nb::class_<SceneIdCudaScan>(module, "SceneIdCudaScan")
    .def(nb::init<sceneid_problem_t const&, sceneid_config_t const&>(),
         nb::arg("problem"), nb::arg("config"))
    .def("solve", &SceneIdCudaScan::solve)
    .def("evaluate", [](SceneIdCudaScan const& scan,
                         nb::object const& poses) {
      std::vector<pose_t> const values =
        poses_from_object(poses, scan.stone_count());
      return scan.evaluate(values);
    }, nb::arg("poses") = nb::none());
  module.def("evaluate_sceneid_scan_cuda", [](
    sceneid_problem_t const& problem,
    sceneid_config_t const& config,
    nb::object const& poses) {
    std::vector<pose_t> const values =
      poses_from_object(poses, problem.stones.size());
    return evaluate_sceneid_scan_cuda(problem, config, values);
  }, nb::arg("problem"), nb::arg("config"), nb::arg("poses") = nb::none());
#endif
}

} // namespace stacking_core::python
