#include "motion_refiner_access.hpp"
#include "../../cuda/packing.hpp"
#include "../../cuda/workspace_access.hpp"
#include "../parallel.hpp"

#include <stacking_core/cuda/context.hpp>
#include <stacking_core/planner/cuda_motion_solver.hpp>

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace stacking_core {
  using namespace cuda_detail;

  namespace {

    using solve_clock_t = std::chrono::steady_clock;

    double seconds_since(solve_clock_t::time_point start) {
      return std::chrono::duration<double>(solve_clock_t::now() - start).count();
    }

    struct request_parts_t {
      SceneView const* scene;
      motion_robot_t const* robot;
      std::span<motion_waypoint_t const> waypoints;
      std::optional<attachment_t> attachment;
    };

    request_parts_t parts(motion_request_t const& request) {
      if (auto const* problem = std::get_if<free_motion_problem_t>(&request.problem)) {
        return {&problem->scene, &problem->robot, problem->waypoints, std::nullopt};
      }
      auto const& problem = std::get<grasped_motion_problem_t>(request.problem);
      return {&problem.scene, &problem.robot, problem.waypoints, problem.attachment};
    }

    // A request's device tables and the view of its sample jobs: the scene,
    // then the robot's collision bodies, as pack_motion_problem numbers them.
    struct request_tables_t {
      motion_problem_tables_t tables;
      SceneView view;
      motion_solve_params_t params;
      std::size_t bodies = 0, geometries = 0;
    };

    request_tables_t make_tables(motion_request_t const& request) {
      request_parts_t const p = parts(request);
      SceneView const& scene = *p.scene;
      std::vector<EntityId> ids;
      std::vector<BodyInstance> bodies;
      for (EntityId id : scene.entityIds()) {
        BodyInstance const& source = scene.body(id);
        ids.push_back(id);
        bodies.emplace_back(body_instance_config_t {
          .id = source.id(),
          .model = source.modelPtr(),
          .frame_from_body = source.frameFromBody(),
          .motion = source.motion(),
          .mobility = source.mobility(),
        });
      }
      for (motion_link_body_t const& binding : p.robot->collision_bodies) {
        ids.push_back(binding.entity);
        bodies.emplace_back(body_instance_config_t {
          .id = binding.entity,
          .model = binding.body_model,
          .frame_from_body = {},
          .motion = {},
          .mobility = mobility_e::kinematic,
        });
      }
      std::size_t geometries = 0;
      for (BodyInstance const& body : bodies) {
        geometries += body.model().geometryCount();
      }
      std::size_t const body_count = bodies.size();
      auto snapshot = std::make_shared<SceneSnapshot>(scene_snapshot_config_t {
        .frame = scene.frame(), .bodies = std::move(bodies)});
      return request_tables_t {
        .tables = pack_motion_problem(scene, *p.robot, p.attachment, request.config),
        .view = SceneView {snapshot, ids},
        .params = pack_motion_solve_params(request.config),
        .bodies = body_count,
        .geometries = geometries,
      };
    }

    motion_batch_t make_batch(std::vector<request_tables_t const*> const& problems) {
      motion_batch_t batch;
      for (request_tables_t const* value : problems) {
        motion_problem_tables_t const& t = value->tables;
        batch.problems.push_back(motion_problem_layout_t {
          .pair_offset = static_cast<int>(batch.pairs.size()),
          .pair_count = static_cast<int>(t.pairs.size()),
          .key_offset = static_cast<int>(batch.keys.size()),
          .key_count = static_cast<int>(t.keys.size()),
          .moving_offset = static_cast<int>(batch.moving_view.size()),
          .params = value->params,
        });
        batch.layouts.push_back(t.layout);
        batch.pairs.insert(batch.pairs.end(), t.pairs.begin(), t.pairs.end());
        batch.keys.insert(batch.keys.end(), t.keys.begin(), t.keys.end());
        batch.queries.insert(batch.queries.end(), t.queries.begin(), t.queries.end());
        batch.moving_view.insert(batch.moving_view.end(), t.moving_view.begin(),
                                 t.moving_view.end());
      }
      return batch;
    }

    motion_segment_t make_segment(int problem, motion_detail::segment_setup_t const& setup) {
      motion_segment_t out;
      out.problem = problem;
      out.steps = static_cast<int>(setup.path.size());
      int const dof = static_cast<int>(setup.q_init.size());
      for (int t = 0; t < out.steps; ++t) {
        for (int d = 0; d < dof; ++d) {
          out.path[t * dof + d] = pack_scalar(setup.path[static_cast<std::size_t>(t)](d));
        }
      }
      for (int d = 0; d < dof; ++d) {
        out.q_init[d] = pack_scalar(setup.q_init(d));
        out.q_goal[d] = pack_scalar(setup.q_goal(d));
      }
      out.tool_goal = pack_pose(setup.tool_goal);
      return out;
    }

    std::vector<Eigen::VectorXd> unpack_path(motion_segment_outcome_t const& outcome, int steps,
                                             int dof) {
      std::vector<Eigen::VectorXd> path(static_cast<std::size_t>(steps), Eigen::VectorXd(dof));
      for (int t = 0; t < steps; ++t) {
        for (int d = 0; d < dof; ++d) {
          path[static_cast<std::size_t>(t)](d) = outcome.path[t * dof + d];
        }
      }
      return path;
    }

    void parallel(std::size_t count, auto const& function) {
      detail::planner_parallel_for(count, 0, [] { return false; }, function);
    }

  }  // namespace

  class CudaMotionSolver::Impl {
  public:
    CudaContext context;
    std::unique_ptr<CudaWorkspace> workspace;
    MotionLaneRunner runner;

    explicit Impl(int device) : context(device) {
    }

    // One job per segment sample, growing the workspace when needed.
    void upload(std::vector<request_tables_t const*> const& lane_tables,
                std::span<motion_segment_t const> segments) {
      std::vector<cuda_scene_item_t> items;
      cuda_capacity_t needed;
      needed.bodies = needed.geometries = 1;
      for (std::size_t l = 0; l < segments.size(); ++l) {
        request_tables_t const& t = *lane_tables[l];
        needed.bodies = std::max(needed.bodies, t.bodies);
        needed.geometries = std::max(needed.geometries, t.geometries);
        for (int s = 0; s < segments[l].steps; ++s) {
          items.push_back(cuda_scene_item_t {
            .request_id = items.size(), .scene = t.view, .body_tags = {}});
        }
      }
      needed.batch = std::max<std::size_t>(1, items.size());
      needed.pairs = needed.contacts = needed.incidences = 1;
      if (workspace) {
        cuda_capacity_t const have = workspace->capacity();
        if (have.batch < needed.batch || have.bodies < needed.bodies ||
            have.geometries < needed.geometries) {
          workspace.reset();
        }
      }
      if (!workspace) {
        workspace = context.create_workspace(needed);
      }
      for (cuda_job_t const& job : workspace->upload(items)) {
        if (job.status != cuda_status_e::ready) {
          throw std::runtime_error("a CUDA motion job failed to upload");
        }
      }
    }
  };

  std::vector<motion_device_evaluation_t> cuda_motion_solver_access_t::evaluate(
    CudaMotionSolver& solver, motion_request_t const& request,
    std::span<motion_detail::segment_setup_t const> setups) {
    CudaMotionSolver::Impl& impl = *solver.impl_;
    request_tables_t const tables = make_tables(request);
    motion_batch_t const batch = make_batch({&tables});
    std::vector<motion_segment_t> segments;
    for (motion_detail::segment_setup_t const& setup : setups) {
      segments.push_back(make_segment(0, setup));
    }
    impl.upload(std::vector<request_tables_t const*>(segments.size(), &tables), segments);
    std::vector<motion_device_evaluation_t> out;
    workspace_access_t::run(*impl.workspace, [&](scene_data_t data, cuda_body_t* bodies,
                                                 cudaStream_t stream) {
      out = impl.runner.evaluate(batch, segments, data, bodies, stream);
    });
    return out;
  }

  CudaMotionSolver::CudaMotionSolver(int device) : impl_(std::make_unique<Impl>(device)) {
  }

  CudaMotionSolver::~CudaMotionSolver() = default;

  std::vector<motion_result_t> CudaMotionSolver::solve(
    std::span<motion_request_t const> requests, cuda_motion_profile_t* profile) {
    cuda_motion_profile_t local;
    cuda_motion_profile_t& stats = profile != nullptr ? *profile : local;
    stats = {};
    auto const start = solve_clock_t::now();
    std::size_t const count = requests.size();
    std::vector<motion_detail::motion_call_state_t> calls;
    calls.reserve(count);
    for (motion_request_t const& request : requests) {
      request_parts_t const p = parts(request);
      calls.push_back(motion_detail::start_motion_call(*p.scene, *p.robot, p.waypoints,
                                                       request.config, p.attachment));
    }
    // Calls the device cannot take run on the CPU.
    std::vector<std::optional<request_tables_t>> tables(count);
    for (std::size_t i = 0; i < count; ++i) {
      if (calls[i].done) {
        continue;
      }
      try {
        tables[i] = make_tables(requests[i]);
      } catch (std::invalid_argument const&) {
        ++stats.cpu_calls;
      }
    }

    stats.call_seconds = seconds_since(start);
    double device_seconds = 0.0;
    std::vector<std::optional<motion_detail::segment_setup_t>> setups(count);
    while (true) {
      auto const segment_start = solve_clock_t::now();
      parallel(count, [&](std::size_t i) { setups[i] = motion_detail::next_segment(calls[i]); });
      stats.segment_seconds += seconds_since(segment_start);
      std::vector<std::size_t> lanes;
      std::vector<std::size_t> cpu;
      for (std::size_t i = 0; i < count; ++i) {
        if (!setups[i].has_value()) {
          continue;
        }
        bool const fits = tables[i].has_value() &&
          static_cast<int>(setups[i]->path.size()) <= motion_max_steps;
        (fits ? lanes : cpu).push_back(i);
      }
      if (lanes.empty() && cpu.empty()) {
        break;
      }
      ++stats.waves;
      std::vector<motion_segment_outcome_t> outcomes;
      if (!lanes.empty()) {
        // One problem per request with a lane.
        std::vector<request_tables_t const*> problems, lane_tables;
        std::vector<int> problem_of(count, -1);
        std::vector<motion_segment_t> segments;
        for (std::size_t i : lanes) {
          if (problem_of[i] < 0) {
            problem_of[i] = static_cast<int>(problems.size());
            problems.push_back(&*tables[i]);
          }
          lane_tables.push_back(&*tables[i]);
          segments.push_back(make_segment(problem_of[i], *setups[i]));
        }
        auto const upload_start = solve_clock_t::now();
        motion_batch_t const batch = make_batch(problems);
        impl_->upload(lane_tables, segments);
        stats.upload_seconds += seconds_since(upload_start);
        auto const device_start = solve_clock_t::now();
        workspace_access_t::run(*impl_->workspace, [&](scene_data_t data, cuda_body_t* bodies,
                                                       cudaStream_t stream) {
          stats.rounds += impl_->runner.solve(batch, segments, data, bodies, stream, outcomes);
        });
        device_seconds += seconds_since(device_start);
      }
      // The FP64 final check of each device path; the CPU optimizes the rest.
      std::vector<std::size_t> work(cpu);
      work.insert(work.end(), lanes.begin(), lanes.end());
      std::vector<int> fallback(work.size(), 0);
      auto const finish_start = solve_clock_t::now();
      parallel(work.size(), [&](std::size_t w) {
        std::size_t const i = work[w];
        motion_detail::segment_setup_t& setup = *setups[i];
        if (w < cpu.size()) {
          motion_detail::solve_segment_in_call(calls[i], std::move(setup));
          return;
        }
        motion_segment_outcome_t const& outcome = outcomes[w - cpu.size()];
        if (outcome.fallback) {
          fallback[w] = 1;
          motion_detail::solve_segment_in_call(calls[i], std::move(setup));
          return;
        }
        motion_detail::finish_segment(
          calls[i], setup,
          unpack_path(outcome, static_cast<int>(setup.path.size()),
                      static_cast<int>(setup.q_init.size())),
          outcome.iters, outcome.converged != 0, outcome.path_change);
      });
      stats.finish_seconds += seconds_since(finish_start);
      for (int value : fallback) {
        stats.fallback_segments += value;
      }
    }
    std::vector<motion_result_t> out;
    out.reserve(count);
    for (motion_detail::motion_call_state_t& call : calls) {
      out.push_back(std::move(call.result));
    }
    stats.device_seconds = device_seconds;
    stats.host_seconds = seconds_since(start) - device_seconds;
    return out;
  }

}  // namespace stacking_core
