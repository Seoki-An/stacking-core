#include "simulator.cuh"
#include "../../cuda/runtime.hpp"
#include "../../cuda/workspace_access.hpp"
#include "config.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <mutex>
#include <set>
#include <stacking_core/simulation/cuda_simulator.hpp>

namespace stacking_core {
using namespace cuda_detail;
// One allocation per job/phase retains canonical poses and motion, without
// per-timestep BodyInstance/model references or SceneSnapshot entity tables.
struct cuda_simulation_sample_storage_t {
  struct body_t {
    pose_t pose;
    motion_t motion;
    mobility_e mobility;
  };
  std::shared_ptr<SceneSnapshot const> scene;
  std::vector<body_t> bodies;
  std::vector<std::size_t> body_indices;
  std::map<EntityId, std::size_t> slots;
};
std::shared_ptr<SceneSnapshot const> cuda_simulation_sample_t::snapshot() const {
  std::vector<BodyInstance> bodies;
  bodies.reserve(storage->body_indices.size());
  for (std::size_t n = 0; n < storage->body_indices.size(); ++n) {
    auto const &original = storage->scene->body(storage->body_indices[n]);
    auto const &sample = storage->bodies.at(offset + n);
    bodies.emplace_back(body_instance_config_t{original.id(), original.modelPtr(),
                                               sample.pose, sample.motion, sample.mobility});
  }
  return std::make_shared<SceneSnapshot>(
      scene_snapshot_config_t{storage->scene->frame(), std::move(bodies)});
}
pose_t const &cuda_simulation_sample_t::pose(EntityId id) const {
  auto it = storage->slots.find(id);
  if (it == storage->slots.end())
    throw std::out_of_range("sample does not contain the entity ID");
  return storage->bodies.at(offset + it->second).pose;
}
Eigen::Matrix<Scalar, Eigen::Dynamic, 7, Eigen::RowMajor>
cuda_simulation_result_t::sample_poses(EntityId id) const {
  Eigen::Matrix<Scalar, Eigen::Dynamic, 7, Eigen::RowMajor> poses(samples.size(), 7);
  for (std::size_t i = 0; i < samples.size(); ++i) {
    auto const &p = samples[i].pose(id);
    poses.row(i) << p.position.transpose(), p.orientation.coeffs().transpose();
  }
  return poses;
}
namespace {
simulation_config_device_t pack(simulation_config_t const &c, double dt) {
  simulation_detail::validate_simulation_config(c);
  simulation_config_device_t out{};
  out.dt = positive(dt);
  for (int r = 0; r < 3; ++r)
    out.gravity[r] = scalar(c.gravity[r]);
  out.linear_damping = scalar(c.linear_damping.value_or(c.damping));
  out.angular_damping = scalar(c.angular_damping.value_or(c.damping));
  out.margin = scalar(c.contact.detection_margin);
  out.beta_init = positive(
      std::clamp(c.solver.beta_init, c.solver.beta_min, c.solver.beta_max));
  out.scale_reference = positive(c.solver.constraint_scale_reference);
  out.patch_eps = positive(c.contact.patch_eps);
  out.patch_damping = scalar(c.contact.patch_damping);
  out.solver = pack_constraint_config(c.solver);
  switch (c.contact.model) {
  case simulation_contact_model_e::single_point:
    out.dim = 3;
    break;
  case simulation_contact_model_e::limit_surface_4d:
    out.dim = 4;
    break;
  case simulation_contact_model_e::limit_surface_6d:
    out.dim = 6;
    break;
  default:
    throw std::invalid_argument("invalid CUDA simulation contact model");
  }
  out.projection_iters = c.contact.projection.max_iters;
  out.projection_tol = positive(c.contact.projection.tol);
  out.friction_ratio = scalar(c.contact.projection.friction_ratio_thresh);
  return out;
}
std::shared_ptr<SceneSnapshot const> snapshot(SceneSnapshot const &input,
                                              cuda_body_t const *data) {
  std::vector<BodyInstance> bodies;
  for (std::size_t n = 0; n < input.bodyCount(); ++n) {
    auto const &original = input.body(n);
    auto const &b = data[n];
    auto const *p = b.frame_from_body.value;
    Quaternion q(p[6], p[3], p[4], p[5]);
    q.normalize();
    bodies.emplace_back(body_instance_config_t{
        original.id(), original.modelPtr(),
        pose_t{Vector3(p[0], p[1], p[2]), q},
        motion_t{Vector3(b.linear[0], b.linear[1], b.linear[2]),
                 Vector3(b.angular[0], b.angular[1], b.angular[2])},
        static_cast<mobility_e>(b.mobility)});
  }
  return std::make_shared<SceneSnapshot>(
      scene_snapshot_config_t{input.frame(), std::move(bodies)});
}
cuda_simulation_status_e status(int s) {
  switch (s) {
  case 1:
    return cuda_simulation_status_e::complete;
  case 2:
    return cuda_simulation_status_e::quiet;
  case 3:
    return cuda_simulation_status_e::motion_limit;
  case 4:
    return cuda_simulation_status_e::capacity_overflow;
  case 5:
    return cuda_simulation_status_e::geometry_failure;
  case 6:
    return cuda_simulation_status_e::numerical_failure;
  case 8:
    return cuda_simulation_status_e::excursion_limit;
  case 9:
    return cuda_simulation_status_e::quiet_impossible;
  default:
    return cuda_simulation_status_e::invalid_job;
  }
}
// Solver iterations per launch. A slow solve then resumes in later rounds
// instead of holding every converged job in the batch at its timestep;
// 128 was fastest of 32-256 on late pyramid and long-wall searches.
constexpr int solve_iteration_budget = 128;
// A graph lives for one phase, so every captured pointer, grid and sample
// stride stays valid. Device status guards retain exact per-job stopping.
void simulation_step(simulation_view_t view, cudaStream_t stream) {
  simulation_prepare(view, stream);
  launch_contact_queries(view.scene, view.queries, view.query_results,
                         view.query_queue, stream);
  simulation_assemble(view, stream);
  solve_constraints(view.constraints, stream, 0);
  simulation_integrate(view, stream);
}
class StepGraph {
  cudaGraphExec_t exec_ = nullptr;

public:
  StepGraph() = default;
  StepGraph(StepGraph const &) = delete;
  StepGraph &operator=(StepGraph const &) = delete;
  ~StepGraph() {
    if (exec_)
      cudaGraphExecDestroy(exec_);
  }
  void launch(simulation_view_t view, cudaStream_t stream) {
    if (!exec_) {
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t next = nullptr;
      check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            "capture simulation steps");
      try {
        for (unsigned i = 0; i < 32; ++i) {
          simulation_step(view, stream);
          check(cudaGetLastError(), "capture simulation step");
        }
      } catch (...) {
        cudaStreamEndCapture(stream, &graph);
        if (graph)
          cudaGraphDestroy(graph);
        throw;
      }
      auto ended = cudaStreamEndCapture(stream, &graph);
      if (ended != cudaSuccess) {
        if (graph)
          cudaGraphDestroy(graph);
        check(ended, "end simulation capture");
      }
      auto instantiated = cudaGraphInstantiate(&next, graph, 0);
      cudaGraphDestroy(graph);
      if (instantiated != cudaSuccess && next)
        cudaGraphExecDestroy(next);
      check(instantiated, "instantiate simulation graph");
      exec_ = next;
    }
    check(cudaGraphLaunch(exec_, stream), "launch simulation graph");
  }
};
// Owned by one simulator and protected by its run mutex. Logical sizes are
// refreshed on every call; only allocations survive between calls.
struct simulation_scratch_t {
  Buffer<constraint_job_t> jobs;
  Buffer<constraint_body_t> nodes;
  Buffer<constraint_contact_tile_t> contacts;
  Buffer<int> adjacency;
  Buffer<simulation_phase_device_t> phase_buffer;
  Buffer<simulation_body_state_t> body_state;
  Buffer<simulation_progress_t> progress_buffer;
  Buffer<float> motion_integrals;
  Buffer<cuda_query_t> query_buffer;
  Buffer<contact_query_result_t> query_results;
  Buffer<unsigned> query_active;
  Buffer<unsigned> count_buffer;
  Buffer<unsigned> query_indices;
  Buffer<unsigned> query_counts;
  Buffer<simulation_feature_t> features;
  Buffer<simulation_geometry_t> geometry;
  Buffer<simulation_warm_t> warm;
  Buffer<unsigned> pair_list;
  Buffer<unsigned> pair_list_count;
  Buffer<cuda_body_t> samples;
  Buffer<unsigned> sample_steps;
};
} // namespace
class CudaSimulator::Impl {
public:
  cuda_capacity_t capacity;
  int device;
  CudaContext context;
  std::unique_ptr<CudaWorkspace> workspace;
  std::mutex mutex;
  std::unique_ptr<simulation_scratch_t> scratch;
  Impl(cuda_capacity_t c, int d) : capacity(c), device(d), context(d) {
    validate_capacity(c);
    if (c.batch > 65535 || c.bodies > INT32_MAX || c.contacts > INT32_MAX / 2 ||
        c.incidences > INT32_MAX)
      throw std::invalid_argument(
          "CUDA simulation capacity exceeds indexing limits");
    workspace = context.create_workspace(c);
    scratch = std::make_unique<simulation_scratch_t>();
  }
  ~Impl() {
    // Release reusable allocations on their owning device, before the context.
    int previous = 0;
    cudaGetDevice(&previous);
    cudaSetDevice(device);
    scratch.reset();
    cudaSetDevice(previous);
  }
};
CudaSimulator::CudaSimulator(cuda_capacity_t c, int d)
    : impl_(std::make_unique<Impl>(c, d)) {}
CudaSimulator::~CudaSimulator() = default;
std::vector<cuda_simulation_result_t>
CudaSimulator::run(std::span<cuda_simulation_problem_t const> problems) {
  auto cap = impl_->capacity;
  if (problems.size() > cap.batch)
    throw std::length_error("CUDA simulation batch capacity exceeded");
  if (problems.empty())
    return {};
  std::lock_guard lock(impl_->mutex);
  DeviceGuard guard(impl_->device);
  std::vector<cuda_scene_item_t> scenes;
  std::vector<std::vector<cuda_query_t>> pairs(problems.size());
  std::vector<cuda_simulation_result_t> results(problems.size());
  std::set<std::uint64_t> ids;
  std::size_t phase_count = 0, pair_capacity = 1;
  for (std::size_t j = 0; j < problems.size(); ++j) {
    auto const &p = problems[j];
    if (!p.scene || !ids.insert(p.request_id).second)
      throw std::invalid_argument(
          "CUDA simulation needs scenes and unique request IDs");
    std::vector<EntityId> entities;
    std::map<EntityId, mobility_e> mobility;
    std::set<EntityId> dynamic_entities;
    std::size_t geometry_count = 0;
    for (std::size_t n = 0; n < p.scene->bodyCount(); ++n) {
      auto const &b = p.scene->body(n);
      entities.push_back(b.id());
      mobility[b.id()] = b.mobility();
      if (b.isDynamic())
        dynamic_entities.insert(b.id());
      geometry_count += b.model().geometryCount();
      for (std::size_t g = 0; g < b.model().geometryCount(); ++g)
        if (b.model().geometry(g).type() == geometry_type_e::point)
          throw std::invalid_argument(
              "CUDA simulation supports DSF and plane geometry");
    }
    // Validate all phase-dependent dynamics before uploading any scene.
    std::uint64_t elapsed_steps = 0;
    for (std::size_t phase_index = 0; phase_index < p.phases.size();
         ++phase_index) {
      auto const &phase = p.phases[phase_index];
      if (phase.continue_previous &&
          (!phase_index || phase.dt != p.phases[phase_index - 1].dt ||
           phase.reset_motion || !phase.mobility.empty() || phase.robustness ||
           p.phases[phase_index - 1].robustness ||
           phase.monitored != p.phases[phase_index - 1].monitored ||
           phase.energy_threshold !=
               p.phases[phase_index - 1].energy_threshold))
        throw std::invalid_argument("continued CUDA phase requires the same "
                                    "dt, roles, monitored bodies and quiet "
                                    "energy criteria");
      if (phase.robustness &&
          (phase.monitored.size() != 1 || !phase.quiet_steps ||
           !std::isfinite(phase.robustness->min_time) ||
           !std::isfinite(phase.robustness->max_time) ||
           phase.robustness->min_time < 0 ||
           phase.robustness->max_time < phase.robustness->min_time))
        throw std::invalid_argument("invalid CUDA robustness stopping rule");
      if (phase.excursion &&
          (phase_index != 0 || phase.robustness ||
           !std::isfinite(phase.excursion->limit) || phase.excursion->limit < 0 ||
           !std::isfinite(phase.excursion->rotation_weight) ||
           phase.excursion->rotation_weight < 0))
        throw std::invalid_argument("excursion stopping requires an independent first phase and finite nonnegative limits");
      if (phase.stop_if_quiet_impossible &&
          (phase_index + 1 != p.phases.size() || !phase.quiet_steps ||
           phase.robustness || phase.excursion))
        throw std::invalid_argument("quiet impossibility stopping requires the final structural phase");
      if (phase.external_force_steps > UINT32_MAX ||
          (!phase.external_forces.empty() && !phase.external_force_steps))
        throw std::invalid_argument("external COM force requires a positive finite step count");
      (void)pack(p.config, phase.dt);
      if (phase.steps > UINT32_MAX || phase.max_total_steps > UINT32_MAX ||
          phase.min_steps > UINT32_MAX ||
          phase.quiet_steps > UINT32_MAX || phase.sample_stride > UINT32_MAX ||
          !std::isfinite(phase.energy_threshold) ||
          phase.energy_threshold < 0 || !std::isfinite(phase.motion_limit) ||
          phase.motion_limit < 0)
        throw std::invalid_argument("invalid CUDA simulation phase");
      elapsed_steps =
          phase.steps + (phase.continue_previous ? elapsed_steps : 0);
      if (elapsed_steps > UINT32_MAX)
        throw std::invalid_argument("continued CUDA phase step count overflow");
      for (auto const &[id, role] : phase.mobility) {
        if (!p.scene->findBody(id) || role < mobility_e::static_body ||
            role > mobility_e::dynamic)
          throw std::invalid_argument(
              "invalid CUDA simulation mobility override");
        mobility[id] = role;
        if (role == mobility_e::dynamic)
          dynamic_entities.insert(id);
      }
      for (auto const& [id, force] : phase.external_forces)
        if (!p.scene->findBody(id) || mobility.at(id) != mobility_e::dynamic ||
            !force.allFinite() || !force.cast<float>().allFinite())
          throw std::invalid_argument("external COM force requires a dynamic scene body and finite XYZ force");
      if (phase.sampled_entities) {
        std::set<EntityId> selected;
        if (phase.sampled_entities->empty())
          throw std::invalid_argument("sampled CUDA entities must be nonempty");
        for (auto id : *phase.sampled_entities)
          if (!p.scene->findBody(id) || !selected.insert(id).second)
            throw std::invalid_argument("sampled CUDA entities must be unique scene IDs");
      }
      for (auto id : phase.monitored)
        if (!p.scene->findBody(id) || !p.scene->body(id).model().hasInertial())
          throw std::invalid_argument(
              "monitored CUDA body requires inertial data");
      for (auto const &[id, role] : mobility)
        if (role == mobility_e::dynamic) {
          auto const &m = p.scene->body(id).model();
          if (!m.hasInertial() ||
              Eigen::LLT<Matrix3>(m.inertial().inertia).info() !=
                  Eigen::Success)
            throw std::invalid_argument(
                "dynamic CUDA body requires positive definite inertia");
        }
    }
    if (p.phases.empty())
      throw std::invalid_argument(
          "CUDA simulation requires at least one phase");
    phase_count = std::max(phase_count, p.phases.size());
    scenes.push_back(
        {p.request_id, SceneView(p.scene, std::move(entities)), {}});
    if (p.scene->bodyCount() <= cap.bodies &&
        geometry_count <= cap.geometries) {
      for (std::size_t a = 0; a < p.scene->bodyCount(); ++a)
        for (std::size_t b = a + 1; b < p.scene->bodyCount(); ++b)
          for (std::size_t ga = 0;
               ga < p.scene->body(a).model().geometryCount(); ++ga)
            for (std::size_t gb = 0;
                 gb < p.scene->body(b).model().geometryCount(); ++gb) {
              if (!dynamic_entities.contains(p.scene->body(a).id()) &&
                  !dynamic_entities.contains(p.scene->body(b).id()))
                continue;
              if (p.scene->body(a).model().geometry(ga).type() ==
                      geometry_type_e::plane &&
                  p.scene->body(b).model().geometry(gb).type() ==
                      geometry_type_e::plane)
                continue;
              // Retain only a bounded prefix; the extra entry rejects the job.
              if (pairs[j].size() <= cap.pairs)
                pairs[j].push_back({cuda_query_kind_e::contact, unsigned(j),
                                    unsigned(a), unsigned(b), unsigned(ga),
                                    unsigned(gb)});
            }
    }
    pair_capacity =
        std::max(pair_capacity, std::min(pairs[j].size(), cap.pairs));
  }
  auto packed = impl_->workspace->upload(scenes);
  std::vector<unsigned> pair_counts(problems.size());
  std::vector<cuda_query_t> queries(
      checked_product(problems.size(), pair_capacity));
  std::vector<simulation_progress_t> progress(problems.size());
  for (std::size_t j = 0; j < problems.size(); ++j) {
    if (packed[j].status == cuda_status_e::ready &&
        pairs[j].size() > cap.pairs) {
      packed[j].status = cuda_status_e::capacity_overflow;
      packed[j].resource = cuda_resource_e::pairs;
      packed[j].required = pairs[j].size();
      packed[j].capacity = cap.pairs;
    }
    if (packed[j].status != cuda_status_e::ready) {
      progress[j].status =
          packed[j].status == cuda_status_e::capacity_overflow ? 4 : 7;
    } else {
      pair_counts[j] = pairs[j].size();
      std::copy(pairs[j].begin(), pairs[j].end(),
                queries.begin() + j * pair_capacity);
    }
  }
  auto batch = problems.size(), tiles = (cap.contacts + 31) / 32;
  auto &jobs = impl_->scratch->jobs;
  jobs.resize(batch);
  auto &nodes = impl_->scratch->nodes;
  nodes.resize(checked_product(batch, cap.bodies));
  auto &contacts = impl_->scratch->contacts;
  contacts.resize(checked_product(batch, tiles));
  auto &adjacency = impl_->scratch->adjacency;
  adjacency.resize(checked_product(batch, cap.incidences));
  auto &phase_buffer = impl_->scratch->phase_buffer;
  phase_buffer.resize(batch);
  auto &body_state = impl_->scratch->body_state;
  body_state.resize(checked_product(batch, cap.bodies));
  auto &progress_buffer = impl_->scratch->progress_buffer;
  progress_buffer.resize(batch);
  auto &motion_integrals = impl_->scratch->motion_integrals;
  motion_integrals.resize(checked_product(batch, cap.bodies));
  auto &query_buffer = impl_->scratch->query_buffer;
  query_buffer.resize(queries.size());
  auto &query_results = impl_->scratch->query_results;
  query_results.resize(queries.size());
  auto &query_active = impl_->scratch->query_active;
  query_active.resize(queries.size());
  auto &count_buffer = impl_->scratch->count_buffer;
  count_buffer.resize(batch);
  auto &query_indices = impl_->scratch->query_indices;
  query_indices.resize(queries.size());
  auto &query_counts = impl_->scratch->query_counts;
  query_counts.resize(3 * batch);
  auto &features = impl_->scratch->features;
  features.resize(queries.size());
  auto &geometry = impl_->scratch->geometry;
  geometry.resize(checked_product(batch, cap.geometries));
  auto &warm = impl_->scratch->warm;
  warm.resize(queries.size());
  auto &pair_list = impl_->scratch->pair_list;
  pair_list.resize(queries.size());
  auto &pair_list_count = impl_->scratch->pair_list_count;
  pair_list_count.resize(1);
  std::vector<cuda_body_t> final_bodies;
  std::vector<simulation_feature_t> final_features;
  std::vector<double> times(batch);
  workspace_access_t::run(*impl_->workspace, [&](scene_data_t scene,
                                                 cuda_body_t *bodies,
                                                 cudaStream_t stream) {
    scene.batch = batch;
    check(cudaMemcpyAsync(scene.jobs, packed.data(), batch * sizeof(cuda_job_t),
                          cudaMemcpyHostToDevice, stream),
          "upload simulation job statuses");
    query_buffer.upload(queries, stream);
    count_buffer.upload(pair_counts, stream);
    progress_buffer.upload(progress, stream);
    jobs.upload(std::vector<constraint_job_t>(batch), stream);
    check(cudaMemsetAsync(motion_integrals.get(), 0, motion_integrals.bytes(),
                          stream),
          "clear simulation metrics");
    check(cudaMemsetAsync(features.get(), 0, features.bytes(), stream),
          "clear simulation features");
    simulation_view_t view{
        scene,
        bodies,
        {jobs.get(), nodes.get(), contacts.get(), adjacency.get(), batch,
         cap.bodies, tiles, cap.incidences},
        phase_buffer.get(),
        body_state.get(),
        progress_buffer.get(),
        motion_integrals.get(),
        query_buffer.get(),
        query_results.get(),
        query_active.get(),
        {query_indices.get(), query_counts.get(), pair_capacity, 0, 0},
        features.get(),
        warm.get(),
        count_buffer.get(),
        nullptr,
        nullptr,
        pair_capacity,
        0,
        cap.contacts};
    view.geometry = geometry.get();
    view.pair_list = pair_list.get();
    view.pair_list_count = pair_list_count.get();
    view.constraints.iteration_budget = solve_iteration_budget;
    std::vector<int> current_mobility(checked_product(batch, cap.bodies));
    for (std::size_t j = 0; j < batch; ++j)
      for (std::size_t n = 0;
           n < problems[j].scene->bodyCount() && n < cap.bodies; ++n)
        current_mobility[j * cap.bodies + n] =
            int(problems[j].scene->body(n).mobility());
    for (std::size_t phase_index = 0; phase_index < phase_count;
         ++phase_index) {
      std::vector<simulation_phase_device_t> phases(batch);
      std::vector<simulation_body_state_t> states(
          checked_product(batch, cap.bodies));
      unsigned steps = 0;
      std::size_t max_iters = 1;
      std::size_t sample_capacity = 1, sample_body_capacity = 1;
      std::vector<std::vector<std::size_t>> sampled_indices(batch);
      for (std::size_t j = 0; j < batch; ++j) {
        if (phase_index >= problems[j].phases.size() || progress[j].status >= 3)
          continue;
        auto const &phase = problems[j].phases[phase_index];
        auto &d = phases[j];
        d.enabled = 1;
        d.config = pack(problems[j].config, phase.dt);
        d.steps = phase.steps;
        if (phase.max_total_steps) {
          auto elapsed = phase.continue_previous ? progress[j].elapsed_steps : 0;
          d.steps = std::min<std::size_t>(d.steps,
              phase.max_total_steps > elapsed ? phase.max_total_steps - elapsed : 0);
        }
        d.min_steps = phase.min_steps;
        d.quiet_steps = phase.quiet_steps;
        d.sample_stride = phase.sample_stride;
        d.energy_threshold = scalar(phase.energy_threshold);
        d.motion_limit = scalar(phase.motion_limit);
        d.reset_motion = phase.reset_motion;
        d.continue_previous = phase.continue_previous;
        d.stop_if_quiet_impossible = phase.stop_if_quiet_impossible;
        if (phase.excursion) {
          d.excursion = 1;
          d.excursion_limit = phase.excursion->limit;
          d.rotation_weight = phase.excursion->rotation_weight;
        }
        if (phase.robustness) {
          d.robustness = 1;
          d.metric_dt = phase.dt;
          d.min_time = phase.robustness->min_time;
          d.max_time = phase.robustness->max_time;
          d.metric_energy_threshold = phase.energy_threshold;
          d.metric_motion_limit = phase.motion_limit;
        }
        steps = std::max(steps, d.steps);
        max_iters = std::max<std::size_t>(max_iters, d.config.solver.max_iters);
        if (phase.sample_stride)
          sample_capacity =
              std::max(sample_capacity, phase.steps / phase.sample_stride + 1);
        for (std::size_t n = 0;
             n < problems[j].scene->bodyCount() && n < cap.bodies; ++n) {
          auto id = problems[j].scene->body(n).id();
          auto &s = states[j * cap.bodies + n];
          auto it = phase.mobility.find(id);
          if (it != phase.mobility.end())
            current_mobility[j * cap.bodies + n] = int(it->second);
          s.mobility = current_mobility[j * cap.bodies + n];
          if (auto f = phase.external_forces.find(id); f != phase.external_forces.end()) {
            for (int a = 0; a < 3; ++a) s.external_force[a] = scalar(f->second[a]);
            s.external_force_steps = phase.external_force_steps;
          }
          if (phase.sample_stride &&
              (!phase.sampled_entities ||
               std::find(phase.sampled_entities->begin(),
                         phase.sampled_entities->end(), id) != phase.sampled_entities->end())) {
            s.sample_slot = static_cast<int>(sampled_indices[j].size());
            sampled_indices[j].push_back(n);
          }
          if (phase.excursion) {
            auto const &ref = problems[j].scene->body(n).frameFromBody();
            for (int a = 0; a < 3; ++a) s.reference_pose[a] = ref.position(a);
            auto q = ref.orientation.normalized();
            for (int a = 0; a < 4; ++a) s.reference_pose[3 + a] = q.coeffs()(a);
          }
          s.monitored =
              phase.monitored.empty()
                  ? s.mobility == 2
                  : std::find(phase.monitored.begin(), phase.monitored.end(),
                              id) != phase.monitored.end();
          if (phase.robustness && s.monitored) {
            auto const &inertial = problems[j].scene->body(n).model().inertial();
            s.mass = inertial.mass;
            for (int row = 0; row < 3; ++row)
              for (int col = 0; col < 3; ++col)
                s.inertia[3 * row + col] = inertial.inertia(row, col);
          }
          auto const &ratios =
              problems[j].config.contact.body_error_reduction_ratio;
          s.error_reduction =
              scalar(ratios.contains(id)
                         ? ratios.at(id)
                         : problems[j].config.contact.error_reduction_ratio);
        }
        if (phase.sample_stride)
          sample_body_capacity = std::max(sample_body_capacity,
              phase.sampled_entities ? sampled_indices[j].size() : cap.bodies);
      }
      auto &samples = impl_->scratch->samples;
      samples.resize(checked_product(checked_product(batch, sample_capacity), sample_body_capacity));
      auto &sample_steps = impl_->scratch->sample_steps;
      sample_steps.resize(checked_product(batch, sample_capacity));
      // Downloads use rectangular sample storage, including unused slots.
      check(cudaMemsetAsync(samples.get(), 0, samples.bytes(), stream),
            "clear simulation samples");
      check(
          cudaMemsetAsync(sample_steps.get(), 0, sample_steps.bytes(), stream),
          "clear simulation sample indices");
      view.samples = samples.get();
      view.sample_steps = sample_steps.get();
      view.sample_capacity = sample_capacity;
      view.sample_body_capacity = sample_body_capacity;
      phase_buffer.upload(phases, stream);
      body_state.upload(states, stream);
      simulation_begin(view, stream);
      // Each job advances its own timesteps: a round steps the jobs whose
      // previous solve converged and resumes the others' bounded solves.
      // Every job stops within steps * ceil(max_iters / budget) rounds.
      StepGraph graph;
      std::size_t rounds =
          std::size_t(steps) * ((max_iters + solve_iteration_budget - 1) /
                                solve_iteration_budget);
      for (std::size_t round = 0; round < rounds; round += 32) {
        graph.launch(view, stream);
        auto completion = progress_buffer.download(stream);
        if (std::none_of(completion.begin(), completion.end(),
                         [](auto const &p) { return p.status == 0; }))
          break;
      }
      check(cudaGetLastError(), "CUDA simulation timestep launch");
      auto previous = progress;
      progress = progress_buffer.download(stream);
      auto solved = jobs.download(stream);
      auto integrals = motion_integrals.download(stream);
      bool has_samples =
          std::any_of(progress.begin(), progress.end(),
                      [](auto const &p) { return p.samples > 0; });
      auto sample_data =
          has_samples ? samples.download(stream) : std::vector<cuda_body_t>{};
      auto sampled_steps =
          has_samples ? sample_steps.download(stream) : std::vector<unsigned>{};
      for (std::size_t j = 0; j < batch; ++j) {
        if (phase_index >= problems[j].phases.size() || previous[j].status >= 3)
          continue;
        auto const &p = progress[j];
        auto const &sol = solved[j];
        results[j].phases.push_back(
            {status(p.status),
             p.steps,
             p.quiet_steps,
             p.energy,
             p.motion_integral,
             {sol.iters, sol.status == 1, sol.primal, sol.dual},
             p.unconverged_steps});
        if (phases[j].robustness) {
          auto &phase_result = results[j].phases.back();
          phase_result.max_energy = p.robustness_energy;
          phase_result.max_motion_integral = p.robustness_integral;
          phase_result.settled_steps = p.settled_steps;
        }
        for (std::size_t n = 0; n < problems[j].scene->bodyCount(); ++n)
          if (states[j * cap.bodies + n].monitored)
            results[j]
                .phases.back()
                .motion_integrals[problems[j].scene->body(n).id()] =
                phases[j].robustness ? p.robustness_integral
                                     : integrals[j * cap.bodies + n];
        if (p.samples) {
          auto storage = std::make_shared<cuda_simulation_sample_storage_t>();
          storage->scene = problems[j].scene;
          storage->body_indices = sampled_indices[j];
          auto count = storage->body_indices.size();
          for (std::size_t slot = 0; slot < count; ++slot)
            storage->slots.emplace(storage->scene->body(storage->body_indices[slot]).id(), slot);
          storage->bodies.reserve(checked_product(p.samples, count));
          for (std::size_t sample = 0; sample < p.samples; ++sample) {
            auto offset = storage->bodies.size();
            auto data = sample_data.data() + (j * sample_capacity + sample) * sample_body_capacity;
            for (std::size_t n = 0; n < count; ++n) {
              auto const &b = data[n];
              auto const *v = b.frame_from_body.value;
              Quaternion q(v[6], v[3], v[4], v[5]);
              q.normalize(); // Match snapshot(): explicit normalization then pose_t.
              pose_t pose{Vector3(v[0], v[1], v[2]), q};
              motion_t motion{Vector3(b.linear[0], b.linear[1], b.linear[2]),
                              Vector3(b.angular[0], b.angular[1], b.angular[2])};
              if (!is_valid(pose) || !is_finite(motion))
                throw std::invalid_argument("invalid CUDA sample pose or motion");
              storage->bodies.push_back({pose, motion, static_cast<mobility_e>(b.mobility)});
            }
            auto step = sampled_steps[j * sample_capacity + sample];
            results[j].samples.push_back(
                {phase_index, step, times[j] + step * phases[j].config.dt, storage, offset});
          }
        }
        times[j] += p.steps * phases[j].config.dt;
        if (p.status == 5 && p.failed_pair >= 0) {
          auto q = pairs[j][p.failed_pair];
          auto const &a = problems[j].scene->body(q.first);
          auto const &b = problems[j].scene->body(q.second);
          auto const &ga = a.model().geometry(std::size_t(q.geometry_first));
          auto const &gb = b.model().geometry(std::size_t(q.geometry_second));
          auto &failure = results[j].geometry_failure.emplace();
          failure.phase = phase_index;
          failure.step = p.steps + 1;
          failure.pair = {{a.id(), ga.id()}, {b.id(), gb.id()}};
          failure.direction_query = ga.type() == geometry_type_e::dsf_vert &&
                                    gb.type() == geometry_type_e::dsf_vert;
          if (failure.direction_query) {
            contact_query_result_t query;
            check(cudaMemcpyAsync(
                      &query,
                      query_results.get() + j * pair_capacity + p.failed_pair,
                      sizeof(query), cudaMemcpyDeviceToHost, stream),
                  "download failed simulation query");
            check(cudaStreamSynchronize(stream),
                  "wait for failed simulation query");
            failure.query.status = query.status;
            failure.query.termination = query.termination;
            failure.query.iters = query.iters;
            failure.query.residual = query.residual;
            failure.query.gap = query.gap;
            failure.query.geometry_first = query.geometry_first;
            failure.query.geometry_second = query.geometry_second;
            std::copy_n(query.point_first, 3, failure.query.point_first);
            std::copy_n(query.point_second, 3, failure.query.point_second);
            std::copy_n(query.normal, 3, failure.query.normal);
          }
        }
      }
    }
    final_bodies.resize(checked_product(batch, cap.bodies));
    check(cudaMemcpyAsync(final_bodies.data(), bodies,
                          final_bodies.size() * sizeof(cuda_body_t),
                          cudaMemcpyDeviceToHost, stream),
          "download simulation states");
    check(cudaMemcpyAsync(packed.data(), scene.jobs, batch * sizeof(cuda_job_t),
                          cudaMemcpyDeviceToHost, stream),
          "download simulation statuses");
    final_features = features.download(stream);
  });
  for (std::size_t j = 0; j < batch; ++j) {
    auto &out = results[j];
    out.job = packed[j];
    out.status = status(progress[j].status);
    if (out.geometry_failure) {
      auto &failure = *out.geometry_failure;
      auto q = pairs[j][progress[j].failed_pair];
      std::copy_n(final_bodies[j * cap.bodies + q.first].frame_from_body.value,
                  7, failure.pose_first.begin());
      std::copy_n(final_bodies[j * cap.bodies + q.second].frame_from_body.value,
                  7, failure.pose_second.begin());
      failure.snapshot =
          snapshot(*problems[j].scene, final_bodies.data() + j * cap.bodies);
      if (!failure.direction_query) {
        auto const &f =
            final_features[j * pair_capacity + progress[j].failed_pair];
        failure.query.status = cuda_query_status_e::nonfinite;
        failure.query.gap = f.gap;
        std::copy_n(f.first, 3, failure.query.point_first);
        std::copy_n(f.second, 3, failure.query.point_second);
        std::copy_n(f.normal, 3, failure.query.normal);
      }
    }
    if (progress[j].status >= 4 && progress[j].status <= 7)
      continue;
    out.snapshot =
        snapshot(*problems[j].scene, final_bodies.data() + j * cap.bodies);
    for (unsigned k = 0; k < pair_counts[j]; ++k) {
      auto const &f = final_features[j * pair_capacity + k];
      if (!f.active || f.contact < 0)
        continue;
      auto q = pairs[j][k];
      auto const &a = problems[j].scene->body(q.first),
                 &b = problems[j].scene->body(q.second);
      contact_feature_t feature{
          {{a.id(), a.model().geometry(std::size_t(q.geometry_first)).id()},
           {b.id(), b.model().geometry(std::size_t(q.geometry_second)).id()}},
          f.gap,
          Vector3(f.first[0], f.first[1], f.first[2]),
          Vector3(f.second[0], f.second[1], f.second[2]),
          Vector3(f.normal[0], f.normal[1], f.normal[2])};
      out.contacts.push_back(
          make_contact(*problems[j].scene, std::move(feature)));
    }
  }
  return results;
}
} // namespace stacking_core
