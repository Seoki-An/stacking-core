#include "../../cuda/runtime.hpp"
#include "../../cuda/workspace_access.hpp"
#include "../validation.hpp"
#include "posegen.cuh"
#include <algorithm>
#include <mutex>
#include <map>
#include <numeric>
#include <stacking_core/posegen/cuda_pose_generator.hpp>
namespace stacking_core {
using namespace cuda_detail;
namespace {
// Force tail sweeps per round. Smaller budgets add rounds whose per-launch
// latency outweighs the shorter waits; 128 was fastest of 16-256 at step 60.
constexpr int force_round_sweeps = 128;
// Replay the same 32-sweep group used between progress checks. All numerical
// state and stopping criteria remain in device buffers. Power-of-two grids
// bound padding while allowing graph reuse as the active scene count shrinks.
// Queued sweeps read the current count/indices from stable device addresses.
class ForceGraph {
  std::map<std::size_t, cudaGraphExec_t> graphs_;
  cudaGraphExec_t direct_ = nullptr;
  std::size_t direct_batch_ = 0;

public:
  ~ForceGraph() {
    if (direct_)
      cudaGraphExecDestroy(direct_);
    for (auto const &[slots, exec] : graphs_)
      if (exec)
        cudaGraphExecDestroy(exec);
  }
  void launch(force_view_t view, cudaStream_t stream, unsigned count) {
    std::size_t slots = 1;
    while (slots < count)
      slots *= 2;
    // CUDA grid.y is limited to 65535, including a rounded final bucket.
    slots = std::min<std::size_t>(slots, 65535);
    if (slots <= force_tail_limit) {
      force_tail(view, stream, slots, 32);
      check(cudaGetLastError(), "launch force tail");
      return;
    }
    bool compact = slots < view.batch;
    if (!compact) {
      // Indirection only pays when it actually removes scheduled blocks.
      slots = view.batch;
      view.active_jobs = nullptr;
      view.active_count = nullptr;
      if (direct_batch_ != slots) {
        if (direct_)
          cudaGraphExecDestroy(direct_);
        direct_ = nullptr;
        direct_batch_ = slots;
      }
    }
    auto &exec = compact ? graphs_[slots] : direct_;
    if (!exec) {
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t next = nullptr;
      check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            "capture force sweeps");
      try {
        for (int i = 0; i < 32; ++i) {
          force_sweep(view, stream, slots);
          check(cudaGetLastError(), "capture force sweep");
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
        check(ended, "end force capture");
      }
      auto instantiated = cudaGraphInstantiate(&next, graph, 0);
      cudaGraphDestroy(graph);
      if (instantiated != cudaSuccess && next)
        cudaGraphExecDestroy(next);
      check(instantiated, "instantiate force graph");
      exec = next;
    }
    check(cudaGraphLaunch(exec, stream), "launch force graph");
  }
};
pose_config_t pack_config(posegen_config_t const &c) {
  pose_config_t p;
  auto const &o = c.objective;
  auto const &tr = c.trust_region;
  auto const &f = c.force_solver;
  p.force.max_iters = f.max_iters;
  p.force.interval = f.beta_update_interval;
  p.force.tol_abs = pack_scalar(f.tol_abs);
  p.force.tol_rel = pack_scalar(f.tol_rel);
  p.force.rho = pack_scalar(o.rho);
  p.force.k_comp = pack_scalar(o.k_comp);
  p.force.eps = pack_scalar(o.eps_cone);
  p.force.gravity = pack_scalar(o.gravity);
  for (int r = 0; r < 6; ++r)
    for (int k = 0; k < 6; ++k)
      p.force.wrench[6 * r + k] = pack_scalar(o.k_wrench(r, k));
  p.beta_contact = pack_scalar(f.beta_contact);
  p.beta_consensus = pack_scalar(f.beta_consensus);
  p.eps_gap = pack_scalar(o.eps_gap);
  p.eps_comp = pack_scalar(o.eps_comp);
  p.eps_target = pack_scalar(o.eps_target);
  p.k_gap = pack_scalar(o.k_gap);
  p.k_gap_c = pack_scalar(o.k_gap_c);
  p.k_target = pack_scalar(o.k_target);
  p.k_potential = pack_scalar(o.k_potential);
  p.k_xy = pack_scalar(o.k_xy);
  p.k_box = pack_scalar(o.k_box);
  p.k_reg = pack_scalar(o.k_reg);
  p.k_lower = pack_scalar(o.k_lower);
  p.w_box = pack_scalar(o.w_box);
  p.has_box_bounds = o.box_bounds.has_value();
  if (o.box_bounds)
    for (int i = 0; i < 4; ++i)
      p.box_bounds[i] = pack_scalar((*o.box_bounds)[i]);
  p.ground_height = pack_scalar(o.ground_height);
  p.k_robust = pack_scalar(o.k_robust);
  p.robust_load = pack_scalar(o.robust_load);
  p.scene_tol = pack_scalar(o.narrow_phase_scene_tol);
  p.candidate_tol = pack_scalar(o.narrow_phase_candidate_tol);
  p.max_iters = tr.max_iters;
  p.tr_eps = pack_scalar(tr.eps);
  p.tr_tol = pack_scalar(tr.tol);
  p.delta_init = pack_scalar(tr.delta_init);
  p.delta_max = pack_scalar(tr.delta_max);
  p.delta_reduce = pack_scalar(tr.delta_reduction_rate);
  p.delta_expand = pack_scalar(tr.delta_expansion_rate);
  p.lower = pack_scalar(tr.delta_lower_thresh);
  p.upper = pack_scalar(tr.delta_upper_thresh);
  p.improvement = pack_scalar(tr.improvement_thresh);
  if (p.force.eps <= 0 || p.force.rho <= 0 || p.force.tol_abs <= 0 ||
      p.beta_contact <= 0 || p.beta_consensus <= 0 || p.tr_tol <= 0 ||
      p.tr_eps <= 0 || p.delta_init <= 0)
    throw std::invalid_argument(
        "CUDA posegen positive configuration underflows FP32");
  return p;
}
} // namespace
class CudaPoseGenerator::Impl {
public:
  int device;
  cuda_capacity_t capacity;
  CudaContext context;
  std::unique_ptr<CudaWorkspace> workspace;
  std::mutex mutex;
  struct Storage {
    Buffer<pose_job_t> jobs;
    Buffer<pose_body_t> bodies;
    Buffer<cuda_query_t> queries;
    Buffer<cuda_query_result_t> features;
    Buffer<unsigned> query_indices, query_counts, flags, active_force;
    Buffer<cuda_direction_config_t> hausdorff;
    Buffer<force_job_t> force_jobs;
    Buffer<force_body_t> force_bodies;
    Buffer<force_contact_block_t> force_contacts;
    Buffer<force_incidence_block_t> incidences;
    Buffer<pose_contact_t> contacts;
    Buffer<pose_warm_t> warm;
    Buffer<int> warm_lookup;
    Buffer<pose_contribution_t> contributions;
    Buffer<pose_output_contact_t> accepted_contacts;
    Buffer<float> accepted_wrenches;
    Buffer<int> accepted_counts;
    std::size_t query_capacity;
    // Force slots per scene; robust solves need 1 + robust_cases.
    int cases;
    ForceGraph sweeps;
    Storage(cuda_capacity_t c, int cases)
        : jobs(c.batch), bodies(checked_product(c.batch, c.bodies)),
          queries(checked_product(c.batch,
                                  c.geometries + 2 * c.pairs + c.bodies + 5)),
          features(queries.count()), query_indices(queries.count()),
          query_counts(checked_product(c.batch, 3)), flags(2),
          active_force(checked_product(c.batch, cases)), hausdorff(c.batch),
          force_jobs(active_force.count()),
          force_bodies(checked_product(force_jobs.count(), c.bodies)),
          force_contacts(force_blocks(checked_product(force_jobs.count(), c.contacts))),
          incidences(force_blocks(checked_product(force_jobs.count(), c.incidences))),
          contacts(checked_product(c.batch, c.contacts)),
          warm(checked_product(force_jobs.count(), c.contacts)),
          warm_lookup(checked_product(contacts.count(), 2)),
          contributions(warm.count()),
          accepted_contacts(contacts.count()),
          accepted_wrenches(checked_product(bodies.count(), 6)),
          accepted_counts(c.batch),
          query_capacity(c.geometries + 2 * c.pairs + c.bodies + 5), cases(cases) {
      auto zero = [](auto &b) {
        check(cudaMemset(b.get(), 0, b.bytes()), "zero posegen storage");
      };
      zero(jobs);
      zero(bodies);
      zero(queries);
      zero(features);
      zero(query_indices);
      zero(query_counts);
      zero(flags);
      zero(active_force);
      zero(hausdorff);
      zero(force_jobs);
      zero(force_bodies);
      zero(force_contacts);
      zero(incidences);
      zero(contacts);
      zero(warm);
      zero(warm_lookup);
      zero(contributions);
      zero(accepted_contacts);
      zero(accepted_wrenches);
      zero(accepted_counts);
    }
    std::size_t bytes() const {
      return jobs.bytes() + bodies.bytes() + queries.bytes() +
             features.bytes() + query_indices.bytes() + query_counts.bytes() +
             flags.bytes() + active_force.bytes() + hausdorff.bytes() + force_jobs.bytes() +
             force_bodies.bytes() + force_contacts.bytes() +
             incidences.bytes() + contacts.bytes() + warm.bytes() +
             warm_lookup.bytes() + contributions.bytes() +
             accepted_contacts.bytes() + accepted_wrenches.bytes() +
             accepted_counts.bytes();
    }
  };
  std::unique_ptr<Storage> storage;
  Impl(cuda_capacity_t c, int d) : device(d), capacity(c), context(d) {
    validate_capacity(c);
    if (c.batch > 65535 || c.bodies > INT32_MAX / 6 ||
        c.geometries > INT32_MAX / 8 || c.pairs > INT32_MAX / 8 ||
        c.contacts > INT32_MAX / 3 || c.incidences > INT32_MAX / 3)
      throw std::invalid_argument(
          "CUDA posegen capacity exceeds indexing limits");
    workspace = context.create_workspace(c);
    DeviceGuard guard(d);
    storage = std::make_unique<Storage>(c, 1);
  }
  ~Impl() {
    int previous = 0;
    cudaGetDevice(&previous);
    if (cudaSetDevice(device) == cudaSuccess) {
      storage.reset();
      cudaSetDevice(previous);
    }
  }
};
CudaPoseGenerator::CudaPoseGenerator(cuda_capacity_t c, int device)
    : impl_(std::make_unique<Impl>(c, device)) {}
CudaPoseGenerator::~CudaPoseGenerator() = default;
std::size_t CudaPoseGenerator::allocated_bytes() const {
  return impl_->storage->bytes() + impl_->workspace->allocated_bytes();
}
std::vector<cuda_posegen_result_t>
CudaPoseGenerator::solve(std::span<posegen_batch_item_t const> items) {
  auto cap = impl_->capacity;
  if (items.size() > cap.batch)
    throw std::length_error("CUDA posegen batch capacity exceeded");
  if (items.empty())
    return {};
  std::lock_guard lock(impl_->mutex);
  DeviceGuard guard(impl_->device);
  std::vector<pose_job_t> jobs(cap.batch);
  std::vector<pose_body_t> bodies(checked_product(cap.batch, cap.bodies));
  std::vector<cuda_direction_config_t> haus(cap.batch);
  std::vector<cuda_scene_item_t> scenes;
  std::vector<std::vector<EntityId>> ids(items.size());
  int force_limit = 0, outer_limit = 0, cases = 1;
  for (std::size_t j = 0; j < items.size(); ++j) {
    auto const &item = items[j];
    auto const &problem = item.problem;
    posegen_detail::validate_config(item.config);
    posegen_detail::validate_problem(problem);
    if (item.config.force_solver.method != posegen_force_solver_e::graph_admm)
      throw std::invalid_argument("CUDA posegen supports only graph_admm");
    auto &p = jobs[j];
    p.config = pack_config(item.config);
    p.delta = p.config.delta_init;
    p.initial =
        pack_pose(problem.scene.body(problem.candidate).frameFromBody());
    p.accepted_pose = p.initial;
    ids[j].assign(problem.scene.entityIds().begin(),
                  problem.scene.entityIds().end());
    // Keep scene pair orientation from the caller; candidate pairs are
    // generated candidate-second on device.
    cuda_scene_item_t scene{item.request_id, problem.scene, {}};
    double total_mass = 0;
    int masses = 0;
    for (std::size_t n = 0; n < ids[j].size(); ++n) {
      auto id = ids[j][n];
      unsigned tag = id == problem.candidate ? 1 : 0;
      if (std::find(problem.targets.begin(), problem.targets.end(), id) !=
          problem.targets.end())
        tag = 2;
      if (std::find(problem.boundaries.begin(), problem.boundaries.end(), id) !=
          problem.boundaries.end())
        tag = 4;
      scene.body_tags.push_back(tag);
      if (tag == 1)
        p.candidate = n;
      auto const &model = problem.scene.body(id).model();
      if (tag != 2) {
        double mass = model.hasInertial() ? model.inertial().mass : 1;
        if (!std::isfinite(mass) || mass < 0 || (!tag && mass == 0))
          throw std::invalid_argument("CUDA posegen invalid mass");
        if (mass > 0) {
          total_mass += mass;
          ++masses;
        }
      }
      for (std::size_t g = 0; g < model.geometryCount(); ++g)
        if (model.geometry(g).type() != geometry_type_e::dsf_vert)
          p.status = 6;
    }
    double mass_scale = masses ? total_mass / masses : 1;
    if (!std::isfinite(mass_scale))
      throw std::invalid_argument("CUDA posegen mass normalization overflow");
    if (ids[j].size() <= cap.bodies)
      for (std::size_t n = 0; n < ids[j].size(); ++n) {
        auto const &model = problem.scene.body(ids[j][n]).model();
        double mass = model.hasInertial() ? model.inertial().mass : 1;
        bodies[j * cap.bodies + n].mass =
            scene.body_tags[n] == 2 ? 0 : pack_scalar(mass / mass_scale);
      }
    auto const &h = item.config.hausdorff;
    // Target containment uses FP32 support directions; avoid rejecting
    // near-stationary queries at the single-precision resolution floor.
    // Contact queries and simulation retain their own tighter tolerance.
    haus[j].dir_tol = 5e-6f;
    haus[j].max_iters = h.max_iters;
    haus[j].radius_init = pack_scalar(h.radius_init);
    haus[j].gain_lower = pack_scalar(h.gain_ratio_lower_thresh);
    haus[j].gain_upper = pack_scalar(h.gain_ratio_upper_thresh);
    haus[j].radius_reduction = pack_scalar(h.radius_reduction_rate);
    haus[j].radius_expansion = pack_scalar(h.radius_expansion_rate);
    scenes.push_back(std::move(scene));
    if (p.config.k_robust > 0)
      cases = 1 + robust_cases;
    force_limit = std::max(force_limit, p.config.force.max_iters);
    outer_limit = std::max(outer_limit, p.config.max_iters);
  }
  // CUDA grid.y bounds the force slots of one launch.
  if (cases * items.size() > 65535)
    throw std::length_error("CUDA posegen robust batch exceeds 13107 scenes");
  // Load-case buffers are allocated by the first robust solve.
  if (impl_->storage->cases < cases)
    impl_->storage = std::make_unique<Impl::Storage>(cap, cases);
  auto packed = impl_->workspace->upload(scenes);
  for (std::size_t j = 0; j < items.size(); ++j) {
    if (packed[j].status != cuda_status_e::ready)
      jobs[j].status =
          packed[j].status == cuda_status_e::capacity_overflow ? 5 : 6;
  }
  auto &s = *impl_->storage;
  std::vector<cuda_query_t> failed_queries(items.size());
  std::vector<cuda_query_result_t> failed_features(items.size());
  std::vector<pose_output_contact_t> contacts;
  std::vector<float> wrenches;
  std::vector<int> counts;
  workspace_access_t::run(*impl_->workspace, [&](scene_data_t scene,
                                                 cuda_body_t *sb,
                                                 cudaStream_t stream) {
    scene.batch = items.size();
    s.jobs.upload(jobs, stream);
    s.bodies.upload(bodies, stream);
    s.hausdorff.upload(haus, stream);
    check(cudaMemsetAsync(s.accepted_counts.get(), 0, s.accepted_counts.bytes(),
                          stream),
          "reset posegen results");
    pose_view_t view{scene,
                     sb,
                     s.jobs.get(),
                     s.bodies.get(),
                     s.queries.get(),
                     s.features.get(),
                     {s.query_indices.get(), s.query_counts.get(),
                      s.query_capacity, cap.geometries + 5,
                      cap.geometries + 5 + cap.pairs},
                     {s.force_jobs.get(), s.force_bodies.get(),
                      {s.force_contacts.get()}, {s.incidences.get()},
                      cases * items.size(),
                      cap.bodies, cap.contacts, cap.incidences,
                      s.active_force.get(), s.flags.get() + 1},
                     s.contacts.get(),
                     s.warm.get(),
                     s.warm_lookup.get(),
                     s.contributions.get(),
                     s.accepted_contacts.get(),
                     s.accepted_wrenches.get(),
                     s.accepted_counts.get(),
                     s.query_capacity,
                     cap.pairs,
                     cases,
                     outer_limit + 1};
    auto progress = [&] {
      pose_progress(view, s.flags.get(), stream);
      check(cudaGetLastError(), "posegen progress");
      return s.flags.download(stream);
    };
    cuda_direction_config_t narrow;
    // Contact directions can stall near the FP32 resolution floor.
    narrow.dir_tol = 5e-6f;
    narrow.max_iters = 1000;
    narrow.radius_init = 1;
    narrow.gain_lower = .75f;
    narrow.gain_upper = .25f;
    narrow.radius_expansion = 2;
    // A force tail stops after this many sweeps, so scenes whose forces
    // converged evaluate and step instead of waiting for the slowest solve;
    // it resumes in the next round. Load cases keep one round per solve.
    int const tail_sweeps = cases > 1 ? force_limit : force_round_sweeps;
    auto solve_forces = [&] {
      auto flags = progress();
      for (int iter = 0; (flags[0] & 2) && iter < force_limit;) {
        std::size_t slots = 1;
        while (slots < flags[1])
          slots *= 2;
        if (slots <= force_tail_limit) {
          // Each tail block sweeps its own scene until it converges or reaches
          // its limit, so the remaining sweeps need no host progress checks.
          force_tail(view.force, stream, slots,
                     std::min(tail_sweeps, force_limit - iter));
          check(cudaGetLastError(), "launch force tail");
          break;
        }
        if (force_limit - iter >= 32) {
          s.sweeps.launch(view.force, stream, flags[1]);
          iter += 32;
          flags = progress();
        } else {
          // Preserve short/non-multiple iteration limits exactly.
          for (; iter < force_limit; ++iter) {
            force_sweep(view.force, stream, flags[1]);
            check(cudaGetLastError(), "posegen force sweep");
          }
        }
      }
    };
    // Each evaluation stops its force solve within ceil(force_limit /
    // tail_sweeps) rounds, and a scene makes at most outer_limit + 1.
    int const rounds = (outer_limit + 1) *
                       std::max(1, (force_limit + tail_sweeps - 1) / tail_sweeps);
    for (int round = 0; round < rounds; ++round) {
      pose_queries(view, stream);
      check(cudaGetLastError(), "posegen queries");
      launch_queued_queries(scene, s.queries.get(), s.features.get(),
                            view.queue, narrow, s.hausdorff.get(), stream);
      pose_graph(view, stream);
      check(cudaGetLastError(), "posegen graph");
      solve_forces();
      if (cases > 1) {
        // Load cases start from the solved nominal forces.
        pose_robust_start(view, stream);
        check(cudaGetLastError(), "posegen load cases");
        solve_forces();
      }
      pose_force_stage(view, stream);
      force_finish(view.force, stream);
      pose_objective(view, stream);
      pose_accept(view, stream);
      pose_step(view, stream);
      check(cudaGetLastError(), "posegen objective/step");
      if (!(progress()[0] & 1))
        break;
    }
    jobs = s.jobs.download(stream, items.size());
    for (std::size_t j = 0; j < items.size(); ++j)
      if (jobs[j].failed_query >= 0) {
        auto index = j * s.query_capacity + jobs[j].failed_query;
        check(cudaMemcpyAsync(&failed_queries[j], s.queries.get() + index,
                              sizeof(cuda_query_t), cudaMemcpyDeviceToHost,
                              stream),
              "failed query");
        check(cudaMemcpyAsync(&failed_features[j], s.features.get() + index,
                              sizeof(cuda_query_result_t),
                              cudaMemcpyDeviceToHost, stream),
              "failed feature");
      }
    contacts = s.accepted_contacts.download(stream);
    wrenches = s.accepted_wrenches.download(stream);
    counts = s.accepted_counts.download(stream);
    check(cudaMemcpyAsync(packed.data(), scene.jobs,
                          items.size() * sizeof(cuda_job_t),
                          cudaMemcpyDeviceToHost, stream),
          "posegen job status");
    check(cudaStreamSynchronize(stream), "posegen results");
  });
  std::vector<cuda_posegen_result_t> result(items.size());
  for (std::size_t j = 0; j < items.size(); ++j) {
    auto const &p = jobs[j];
    auto &out = result[j];
    out.request_id = items[j].request_id;
    out.job = packed[j];
    out.geometry_rejections = p.geometry_rejections;
    if (p.status == 6 && out.job.status == cuda_status_e::ready) {
      out.job.status = cuda_status_e::unsupported_input;
      out.job.resource = cuda_resource_e::geometries;
    }
    if (p.failed_query >= 0) {
      out.failed_query = failed_queries[j];
      out.failed_feature = failed_features[j];
    }
    out.status = p.status == 1   ? cuda_posegen_status_e::converged
                 : p.status == 2 ? cuda_posegen_status_e::iteration_limit
                 : p.status == 3 ? cuda_posegen_status_e::geometry_failure
                 : p.status == 5 ? cuda_posegen_status_e::capacity_overflow
                 : p.status == 7 ? cuda_posegen_status_e::precision_limit
                 : p.status == 6 ? cuda_posegen_status_e::unsupported_input
                                 : cuda_posegen_status_e::numerical_failure;
    if (!p.valid)
      continue;
    posegen_result_t r;
    auto const *pose = p.accepted_pose.value;
    r.optimal_pose = {Vector3(pose[0], pose[1], pose[2]),
                      Quaternion(pose[6], pose[3], pose[4], pose[5])};
    out.objective = p.current.value;
    for (int a = 0; a < 6; ++a) {
      out.gradient[a] = p.current.grad[a];
      for (int b = 0; b < 6; ++b)
        out.hessian(a, b) = p.current.hess[6 * a + b];
    }
    r.c_comp = p.current.force.c_comp;
    r.c_gap = p.current.c_gap;
    r.solver.iters = p.iters;
    r.solver.accepted_iters = p.accepted;
    r.solver.objective_evals = p.evals;
    r.solver.converged = p.status == 1;
    r.solver.grad_norm = out.gradient.norm();
    r.solver.trust_region_radius = p.delta;
    r.solver.scene_graph_rebuilds = p.rebuilds;
    r.solver.scene_graph_reuses = p.reuses;
    r.solver.force_solver = {p.current.force.iters, p.current.force.status == 1,
                             p.current.force.primal, p.current.force.dual};
    // Like the CPU objective, report the candidate and placed bodies with
    // contacts; the rest lie outside the candidate's contact component.
    std::vector<bool> touched(ids[j].size());
    for (int c = 0; c < counts[j]; ++c) {
      auto const &e = contacts[j * cap.contacts + c];
      touched[e.first] = true;
      if (e.second >= 0)
        touched[e.second] = true;
    }
    for (std::size_t n = 0; n < ids[j].size(); ++n) {
      if (scenes[j].body_tags[n] & 2)
        continue;
      auto id = ids[j][n];
      r.contact_force[id] = {};
      r.contact_point[id] = {};
      r.contact_normal[id] = {};
      if (!(scenes[j].body_tags[n] & 4) &&
          ((scenes[j].body_tags[n] & 1) || touched[n]))
        for (int k = 0; k < 6; ++k)
          r.net_wrench[id][k] = wrenches[(j * cap.bodies + n) * 6 + k];
    }
    std::vector<int> order(counts[j]);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      auto key = [&](int c) {
        auto const &e = contacts[j * cap.contacts + c];
        return std::tuple{e.second >= 0, ids[j][e.first].value(),
                          e.second < 0 ? 0 : ids[j][e.second].value()};
      };
      return key(a) < key(b);
    });
    for (int c : order) {
      auto const &e = contacts[j * cap.contacts + c];
      if (e.gap >= p.config.scene_tol)
        continue;
      for (int side = 0; side < (e.second < 0 ? 1 : 2); ++side) {
        auto id = ids[j][side ? e.second : e.first];
        r.contact_force[id].emplace_back(e.force[side][0], e.force[side][1],
                                         e.force[side][2]);
        r.contact_point[id].emplace_back(e.point[side][0], e.point[side][1],
                                         e.point[side][2]);
        float sign = e.second < 0 || side ? -1.f : 1.f;
        r.contact_normal[id].emplace_back(
            sign * e.normal[0], sign * e.normal[1], sign * e.normal[2]);
      }
    }
    auto const &forces = r.contact_force[items[j].problem.candidate];
    r.candidate_contact_forces.resize(3, forces.size());
    for (std::size_t c = 0; c < forces.size(); ++c)
      r.candidate_contact_forces.col(c) = forces[c];
    out.result = std::move(r);
  }
  return result;
}
} // namespace stacking_core
