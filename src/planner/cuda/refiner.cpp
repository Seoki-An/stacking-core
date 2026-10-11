#include "refiner_access.hpp"
#include "../../cuda/packing.hpp"
#include "../../cuda/workspace_access.hpp"
#include "../grasp/evaluation.hpp"
#include "../grasp/se3.hpp"
#include "../parallel.hpp"

#include <stacking_core/collision.hpp>
#include <stacking_core/cuda/context.hpp>
#include <stacking_core/geometry/plane.hpp>
#include <stacking_core/planner/cuda_grasp_refiner.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <map>
#include <tuple>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace stacking_core {
  using namespace cuda_detail;

  namespace {

    using refine_clock_t = std::chrono::steady_clock;

    double seconds_since(refine_clock_t::time_point start) {
      return std::chrono::duration<double>(refine_clock_t::now() - start).count();
    }

    cuda_query_t contact_query(std::uint32_t first, std::uint32_t geometry_first,
                               std::uint32_t second, std::uint32_t geometry_second) {
      cuda_query_t query;
      query.kind = cuda_query_kind_e::contact;
      query.first = first;
      query.geometry_first = geometry_first;
      query.second = second;
      query.geometry_second = geometry_second;
      return query;
    }

    // One problem's tables before padding, and the job view of each phase.
    struct problem_tables_t {
      grasp_problem_layout_t layout;
      grasp_hand_t hand;
      grasp_assembly_t assembly;
      std::vector<cuda_pose_t> phase_from_ref;
      std::vector<int> hand_view;
      std::vector<std::vector<cuda_query_t>> queries;
      std::vector<std::vector<float>> margins;
      std::vector<int> supports;
      std::vector<grasp_obstacle_row_t> rows;
      std::vector<grasp_simulation_entry_t> simulation_entries;
      std::vector<SceneView> views;
      std::size_t bodies = 0, geometries = 0;
    };

    // The views, queries and rows of evaluate_grasp for one problem, with
    // hand_stride hand body slots per phase.
    // simulation_margins: target, obstacle and plane margins of the
    // simulation candidates of the first phase.
    problem_tables_t make_problem(grasp_problem_t const& problem,
                                  grasp_generation_config_t const& config, int hand_stride,
                                  std::array<float, 3> const& simulation_margins = {}) {
      gripper_model_t const& gripper = problem.gripper;
      problem_tables_t out;
      out.hand = pack_grasp_hand(gripper);
      out.assembly = pack_grasp_assembly(problem, config);
      int const B = static_cast<int>(gripper.collision_bodies.size());
      int const S = hand_stride;
      std::size_t const phases = problem.phases.size();
      out.layout.phases = static_cast<int>(phases);
      out.layout.hand_bodies = B;
      std::vector<grasp_detail::hand_body_t> const seed_hand =
        grasp_detail::instantiate_hand(gripper, problem.seed, true);

      // Open copies need entity IDs of their own.
      std::uint64_t next_id = 0;
      for (phase_scene_t const& phase : problem.phases) {
        for (EntityId id : phase.scene.entityIds()) {
          next_id = std::max(next_id, id.value());
        }
      }
      for (grasp_link_body_t const& binding : gripper.collision_bodies) {
        next_id = std::max(next_id, binding.entity.value());
      }

      phase_scene_t const& ref = problem.phases.front();
      pose_t const ref_target = ref.scene.body(ref.target).frameFromBody();
      // First-phase queries by (hand slot, obstacle, geometries), with
      // whether the obstacle geometry is a plane, and target queries by
      // (hand body, geometries).
      std::map<std::tuple<int, std::uint64_t, std::size_t, std::size_t>, std::pair<int, bool>>
        obstacle_query;
      std::map<std::tuple<int, std::size_t, std::size_t>, int> target_query;
      out.queries.resize(phases);
      out.margins.resize(phases);
      out.supports.assign(phases, 0);
      out.hand_view.assign(phases * 2 * S, -1);
      for (std::size_t p = 0; p < phases; ++p) {
        phase_scene_t const& phase = problem.phases[p];
        std::vector<cuda_query_t>& queries = out.queries[p];
        out.phase_from_ref.push_back(pack_pose(compose(
          phase.scene.body(phase.target).frameFromBody(), inverse(ref_target))));

        std::vector<EntityId> ids;
        std::vector<BodyInstance> bodies;
        for (EntityId id : phase.scene.entityIds()) {
          BodyInstance const& source = phase.scene.body(id);
          ids.push_back(id);
          bodies.emplace_back(body_instance_config_t {
            .id = source.id(),
            .model = source.modelPtr(),
            .frame_from_body = source.frameFromBody(),
            .motion = source.motion(),
            .mobility = source.mobility(),
          });
        }
        auto add_hand = [&](int slot, EntityId id,
                            std::shared_ptr<BodyModel const> const& model) {
          out.hand_view[p * 2 * S + slot] = static_cast<int>(ids.size());
          ids.push_back(id);
          bodies.emplace_back(body_instance_config_t {
            .id = id,
            .model = model,
            .frame_from_body = {},
            .motion = {},
            .mobility = mobility_e::kinematic,
          });
        };
        for (int b = 0; b < B; ++b) {
          add_hand(b, gripper.collision_bodies[b].entity,
                   gripper.collision_bodies[b].body_model);
        }
        for (int b = 0; b < B; ++b) {
          if (seed_hand[b].moves_with_opening) {
            add_hand(S + b, EntityId {++next_id}, gripper.collision_bodies[b].body_model);
          }
        }
        std::size_t geometries = 0;
        for (BodyInstance const& body : bodies) {
          geometries += body.model().geometryCount();
        }
        out.bodies = std::max(out.bodies, bodies.size());
        out.geometries = std::max(out.geometries, geometries);
        auto snapshot = std::make_shared<SceneSnapshot>(scene_snapshot_config_t {
          .frame = phase.scene.frame(),
          .bodies = std::move(bodies),
        });
        out.views.emplace_back(snapshot, ids);
        auto view_index = [&](EntityId id) {
          return static_cast<std::uint32_t>(
            std::find(ids.begin(), ids.end(), id) - ids.begin());
        };

        // The rows of add_obstacle_clearance, in its order.
        for (int i = 0; i < 2 * B; ++i) {
          int const slot = i < B ? i : S + i - B;
          int const hand_view = out.hand_view[p * 2 * S + slot];
          if (hand_view < 0) {
            continue;
          }
          BodyModel const& hand_model = *gripper.collision_bodies[i % B].body_model;
          for (EntityId id : phase.scene.entityIds()) {
            if (id == phase.target) {
              continue;
            }
            BodyInstance const& obstacle = phase.scene.body(id);
            for (std::size_t g = 0; g < hand_model.geometryCount(); ++g) {
              Geometry const& geometry = hand_model.geometry(g);
              for (std::size_t j = 0; j < obstacle.model().geometryCount(); ++j) {
                Geometry const& other = obstacle.model().geometry(j);
                if (!supports_collision_pair(geometry.type(), other.type())) {
                  continue;
                }
                if (geometry.type() != geometry_type_e::dsf_vert) {
                  throw std::invalid_argument(
                    "CUDA grasp refinement needs DSF gripper geometries");
                }
                bool const plane = other.type() == geometry_type_e::plane;
                if (!plane && other.type() != geometry_type_e::dsf_vert) {
                  throw std::invalid_argument(
                    "CUDA grasp refinement needs DSF or plane obstacles");
                }
                cuda_query_t query = contact_query(
                  static_cast<std::uint32_t>(hand_view), static_cast<std::uint32_t>(g),
                  view_index(id), static_cast<std::uint32_t>(j));
                if (plane) {
                  auto const& surface = static_cast<PlaneGeometry const&>(other);
                  Vector3 const normal = surface.normal(obstacle.frameFromBody());
                  query.kind = cuda_query_kind_e::ground;
                  query.second = 0;
                  query.geometry_second = 0;
                  for (int k = 0; k < 3; ++k) {
                    query.direction[k] = pack_scalar(normal[k]);
                  }
                  query.bound =
                    pack_scalar(normal.dot(surface.center(obstacle.frameFromBody())));
                  ++out.supports[p];
                }
                float const margin = pack_scalar(
                  plane ? config.plane_separate_margin : config.separate_margin);
                if (p == 0) {
                  obstacle_query[{slot, id.value(), g, j}] = {static_cast<int>(queries.size()), plane};
                }
                out.rows.push_back(grasp_obstacle_row_t {
                  .phase = static_cast<int>(p),
                  .query = static_cast<int>(queries.size()),
                  .hand = slot,
                  .margin = margin,
                });
                queries.push_back(query);
                out.margins[p].push_back(margin);
              }
            }
          }
        }
        if (p != 0) {
          continue;
        }
        // The target pairs of pack_grasp_assembly, in its order.
        out.layout.target_query = static_cast<int>(queries.size());
        BodyInstance const& target = phase.scene.body(phase.target);
        for (int b = 0; b < B; ++b) {
          BodyModel const& hand_model = *gripper.collision_bodies[b].body_model;
          for (std::size_t g = 0; g < hand_model.geometryCount(); ++g) {
            for (std::size_t t = 0; t < target.model().geometryCount(); ++t) {
              Geometry const& other = target.model().geometry(t);
              if (!supports_collision_pair(hand_model.geometry(g).type(), other.type())) {
                continue;
              }
              if (other.type() != geometry_type_e::dsf_vert) {
                throw std::invalid_argument("CUDA grasp refinement needs a DSF target");
              }
              target_query[{b, g, t}] = static_cast<int>(queries.size());
              queries.push_back(contact_query(
                static_cast<std::uint32_t>(out.hand_view[b]), static_cast<std::uint32_t>(g),
                view_index(phase.target), static_cast<std::uint32_t>(t)));
              out.margins[p].push_back(0.f);
            }
          }
        }
      }
      out.layout.obstacle_rows = static_cast<int>(out.rows.size());
      out.layout.row_count = out.layout.obstacle_rows + out.assembly.slot_count + 4;

      // evaluate_grasp_dynamics_contacts: the closed hand against every
      // scene body, then the moving open bodies against the obstacles, in
      // brute-force pair order.
      auto const& [target_margin, obstacle_margin, plane_margin] = simulation_margins;
      auto side_of = [&](int b, std::size_t g) {
        GeometryId const geometry = gripper.collision_bodies[b].body_model->geometry(g).id();
        for (grasp_contact_geometry_t const& role : gripper.contact_geometries) {
          if (role.entity == gripper.collision_bodies[b].entity && role.geometry == geometry) {
            return role.side == grasp_contact_side_e::left ? 0 : 1;
          }
        }
        return -1;
      };
      for (int open = 0; open < 2; ++open) {
        for (int b = 0; b < B; ++b) {
          int const slot = open ? S + b : b;
          if (out.hand_view[slot] < 0) {
            continue;
          }
          BodyModel const& hand_model = *gripper.collision_bodies[b].body_model;
          for (EntityId id : ref.scene.entityIds()) {
            bool const target = id == ref.target;
            if (target && open) {
              continue;
            }
            BodyModel const& other = ref.scene.body(id).model();
            for (std::size_t g = 0; g < hand_model.geometryCount(); ++g) {
              for (std::size_t j = 0; j < other.geometryCount(); ++j) {
                if (!supports_collision_pair(hand_model.geometry(g).type(), other.geometry(j).type())) {
                  continue;
                }
                if (target) {
                  out.simulation_entries.push_back(grasp_simulation_entry_t {
                    .query = target_query.at({b, g, j}), .hand = slot,
                    .margin = target_margin, .side = side_of(b, g)});
                } else {
                  auto const& [query, plane] = obstacle_query.at({slot, id.value(), g, j});
                  out.simulation_entries.push_back(grasp_simulation_entry_t {
                    .query = query, .hand = slot,
                    .margin = plane ? plane_margin : obstacle_margin, .side = -1});
                }
              }
            }
          }
        }
      }
      out.layout.simulation_count = static_cast<int>(out.simulation_entries.size());
      return out;
    }

    // The batch layout and the job view of each phase of every problem.
    struct batch_scene_t {
      grasp_batch_t batch;
      std::vector<std::vector<SceneView>> views;
      std::size_t bodies = 0, geometries = 0;
    };

    batch_scene_t make_batch(std::span<grasp_problem_t const> problems,
                             grasp_generation_config_t const& config,
                             std::array<float, 3> const& simulation_margins = {}) {
      batch_scene_t out;
      grasp_batch_t& batch = out.batch;
      for (grasp_problem_t const& problem : problems) {
        batch.hand_stride = std::max(
          batch.hand_stride, static_cast<int>(problem.gripper.collision_bodies.size()));
      }
      std::vector<problem_tables_t> tables;
      int contacts = 0, row_stride = 0;
      for (grasp_problem_t const& problem : problems) {
        problem_tables_t& t = tables.emplace_back(
          make_problem(problem, config, batch.hand_stride, simulation_margins));
        for (std::size_t p = 0; p < t.queries.size(); ++p) {
          batch.support_capacity = std::max(batch.support_capacity, t.supports[p]);
          contacts = std::max(contacts, static_cast<int>(t.queries[p].size()) - t.supports[p]);
        }
        row_stride = std::max(row_stride, t.layout.row_count);
        out.bodies = std::max(out.bodies, t.bodies);
        out.geometries = std::max(out.geometries, t.geometries);
      }
      int const cap = std::max(1, batch.support_capacity + contacts);
      batch.query_capacity = cap;
      // The distinct first geometries of every phase's queries.
      std::vector<std::vector<std::pair<int, int>>> keys;
      for (problem_tables_t const& t : tables) {
        for (std::vector<cuda_query_t> const& queries : t.queries) {
          std::vector<std::pair<int, int>>& phase = keys.emplace_back();
          for (cuda_query_t const& query : queries) {
            std::pair<int, int> const key {static_cast<int>(query.first),
                                           static_cast<int>(query.geometry_first)};
            if (std::find(phase.begin(), phase.end(), key) == phase.end()) {
              phase.push_back(key);
            }
          }
          batch.hand_key_capacity =
            std::max(batch.hand_key_capacity, static_cast<int>(phase.size()));
        }
      }
      batch.hand_key_capacity = std::max(1, batch.hand_key_capacity);
      for (problem_tables_t& t : tables) {
        t.layout.phase_offset = static_cast<int>(batch.phase_from_ref.size());
        t.layout.row_offset = static_cast<int>(batch.rows.size());
        t.layout.simulation_offset = static_cast<int>(batch.simulation_entries.size());
        batch.simulation_entries.insert(batch.simulation_entries.end(),
                                        t.simulation_entries.begin(), t.simulation_entries.end());
        batch.problems.push_back(t.layout);
        batch.hands.push_back(t.hand);
        batch.assemblies.push_back(t.assembly);
        batch.phase_from_ref.insert(batch.phase_from_ref.end(), t.phase_from_ref.begin(),
                                    t.phase_from_ref.end());
        batch.hand_view.insert(batch.hand_view.end(), t.hand_view.begin(), t.hand_view.end());
        for (std::size_t p = 0; p < t.queries.size(); ++p) {
          std::vector<std::pair<int, int>> const& phase_keys =
            keys[batch.query_counts.size()];
          batch.hand_key_counts.push_back(static_cast<int>(phase_keys.size()));
          for (int k = 0; k < batch.hand_key_capacity; ++k) {
            bool const used = k < static_cast<int>(phase_keys.size());
            batch.hand_keys.push_back(used ? phase_keys[k].first : 0);
            batch.hand_keys.push_back(used ? phase_keys[k].second : 0);
          }
          for (int q = 0; q < cap; ++q) {
            int index = -1;
            if (q < static_cast<int>(t.queries[p].size())) {
              std::pair<int, int> const key {static_cast<int>(t.queries[p][q].first),
                                             static_cast<int>(t.queries[p][q].geometry_first)};
              index = static_cast<int>(
                std::find(phase_keys.begin(), phase_keys.end(), key) - phase_keys.begin());
            }
            batch.query_hand.push_back(index);
          }
          batch.query_counts.push_back(static_cast<int>(t.queries[p].size()));
          t.queries[p].resize(cap);
          t.margins[p].resize(cap);
          batch.queries.insert(batch.queries.end(), t.queries[p].begin(), t.queries[p].end());
          batch.query_margin.insert(batch.query_margin.end(), t.margins[p].begin(),
                                    t.margins[p].end());
        }
        batch.rows.insert(batch.rows.end(), t.rows.begin(), t.rows.end());
        out.views.push_back(std::move(t.views));
      }
      batch.solve = pack_grasp_solve_params(config, row_stride);
      batch.force_enabled = config.force.enabled;
      if (config.force.enabled) {
        batch.force = pack_grasp_force_params(config.force);
      }
      return out;
    }

    // The device evaluates the force term with the cone_admm solver.
    grasp_generation_config_t device_config(grasp_generation_config_t config) {
      if (config.force.enabled) {
        config.force.solver = grasp_force_solver_e::cone_admm;
      }
      return config;
    }

    grasp_result_t invalid_result(planner_failure_t failure) {
      return grasp_result_t {
        .status = solve_status_e::invalid_problem,
        .candidates = {},
        .selected_index = std::nullopt,
        .failure = std::move(failure),
      };
    }

    grasp_t unpack_grasp(cuda_pose_t const& pose, float opening) {
      return grasp_t {
        .frame_from_grasp =
          pose_t {
            Vector3 {pose.value[0], pose.value[1], pose.value[2]},
            Quaternion {pose.value[6], pose.value[3], pose.value[4], pose.value[5]}
              .normalized()},
        .opening = opening,
      };
    }

  }  // namespace

  class CudaGraspRefiner::Impl {
  public:
    CudaContext context;
    std::unique_ptr<CudaWorkspace> workspace;
    GraspLaneRunner runner;

    explicit Impl(int device) : context(device) {
    }

    // Uploads one job per lane and phase of its problem, growing the
    // workspace when needed.
    void upload(batch_scene_t const& scene, std::span<int const> lane_problem) {
      std::vector<cuda_scene_item_t> items;
      for (int k : lane_problem) {
        for (SceneView const& view : scene.views[k]) {
          items.push_back(cuda_scene_item_t {
            .request_id = items.size(), .scene = view, .body_tags = {}});
        }
      }
      cuda_capacity_t needed;
      needed.batch = items.size();
      needed.bodies = scene.bodies;
      needed.geometries = scene.geometries;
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
          throw std::runtime_error("a CUDA grasp refinement job failed to upload");
        }
      }
    }
  };

  std::vector<grasp_device_evaluation_t> cuda_grasp_refiner_access_t::evaluate(
    CudaGraspRefiner& refiner, grasp_problem_t const& problem, std::span<grasp_t const> grasps,
    grasp_generation_config_t const& config) {
    CudaGraspRefiner::Impl& impl = *refiner.impl_;
    batch_scene_t const scene = make_batch(std::span {&problem, 1}, config);
    std::vector<int> const lane_problem(grasps.size(), 0);
    impl.upload(scene, lane_problem);
    std::vector<cuda_pose_t> poses;
    std::vector<float> openings;
    for (grasp_t const& grasp : grasps) {
      poses.push_back(pack_pose(grasp.frame_from_grasp));
      openings.push_back(pack_scalar(grasp.opening));
    }
    std::vector<grasp_device_evaluation_t> out;
    workspace_access_t::run(*impl.workspace, [&](scene_data_t data, cuda_body_t* bodies,
                                                 cudaStream_t stream) {
      out = impl.runner.evaluate(scene.batch, lane_problem, poses, openings, data, bodies, stream);
    });
    return out;
  }

  namespace {

    // Valid joint problems as batch lanes: their pose-space problems, robot
    // sides and starting variables.
    struct joint_lanes_input_t {
      std::vector<std::size_t> index;
      std::vector<grasp_problem_t> grasps;
      std::vector<joint_problem_t> joints;
      std::vector<float> variables;
      std::vector<int> lane_problem;
    };

    joint_lanes_input_t joint_lanes_input(std::span<joint_grasp_problem_t const> problems,
                                          grasp_generation_config_t const& config,
                                          std::vector<joint_grasp_result_t>* out) {
      joint_lanes_input_t in;
      for (std::size_t i = 0; i < problems.size(); ++i) {
        joint_grasp_problem_t const& problem = problems[i];
        if (auto failure = grasp_detail::validate_joint_problem(problem, config)) {
          if (out != nullptr) {
            (*out)[i] = joint_grasp_result_t {
              .status = solve_status_e::invalid_problem,
              .candidates = {},
              .selected_index = std::nullopt,
              .failure = *failure,
            };
          }
          continue;
        }
        in.lane_problem.push_back(static_cast<int>(in.grasps.size()));
        in.index.push_back(i);
        in.grasps.push_back(problem.grasp);
        in.joints.push_back(pack_joint_problem(problem));
        Eigen::VectorXd const x = grasp_detail::initial_joint_variables(problem);
        for (Eigen::Index k = 0; k < joint_max_dim; ++k) {
          in.variables.push_back(k < x.size() ? pack_scalar(x(k)) : 0.f);
        }
      }
      return in;
    }

  }  // namespace

  std::vector<joint_device_evaluation_t> cuda_grasp_refiner_access_t::evaluate_joint(
    CudaGraspRefiner& refiner, std::span<joint_grasp_problem_t const> problems,
    grasp_generation_config_t const& config) {
    CudaGraspRefiner::Impl& impl = *refiner.impl_;
    joint_lanes_input_t const in = joint_lanes_input(problems, config, nullptr);
    batch_scene_t const scene = make_batch(in.grasps, device_config(config));
    impl.upload(scene, in.lane_problem);
    std::vector<joint_device_evaluation_t> out;
    workspace_access_t::run(*impl.workspace, [&](scene_data_t data, cuda_body_t* bodies,
                                                 cudaStream_t stream) {
      out = impl.runner.evaluate_joint(scene.batch, in.lane_problem, in.joints, in.variables,
                                       data, bodies, stream);
    });
    return out;
  }

  CudaGraspRefiner::CudaGraspRefiner(int device) : impl_(std::make_unique<Impl>(device)) {
  }

  CudaGraspRefiner::~CudaGraspRefiner() = default;

  std::vector<std::vector<grasp_result_t>> CudaGraspRefiner::refine(
    std::span<cuda_grasp_refinement_item_t const> items, grasp_generation_config_t const& config,
    cuda_grasp_refinement_profile_t* profile) {
    if (profile != nullptr) {
      *profile = {};
    }
    auto const setup_start = refine_clock_t::now();
    std::vector<std::vector<grasp_result_t>> out(items.size());
    // Valid problems with seeds become the batch's problems.
    std::vector<grasp_problem_t> problems;
    std::vector<std::size_t> item_of_problem;
    std::vector<int> lane_problem;
    std::vector<cuda_pose_t> poses;
    std::vector<float> openings;
    for (std::size_t i = 0; i < items.size(); ++i) {
      cuda_grasp_refinement_item_t const& item = items[i];
      if (item.seeds.empty()) {
        continue;
      }
      grasp_problem_t problem {
        .phases = item.problem.phases, .gripper = item.problem.gripper,
        .seed = item.seeds.front()};
      if (auto failure = grasp_detail::validate_grasp_problem(problem, config)) {
        out[i].assign(item.seeds.size(), invalid_result(*failure));
        continue;
      }
      for (grasp_t const& seed : item.seeds) {
        lane_problem.push_back(static_cast<int>(problems.size()));
        poses.push_back(pack_pose(seed.frame_from_grasp));
        openings.push_back(pack_scalar(seed.opening));
      }
      problems.push_back(std::move(problem));
      item_of_problem.push_back(i);
    }
    if (problems.empty()) {
      return out;
    }
    batch_scene_t const scene = make_batch(problems, device_config(config));
    impl_->upload(scene, lane_problem);
    double const setup = seconds_since(setup_start);

    auto const device_start = refine_clock_t::now();
    std::vector<grasp_lane_outcome_t> outcomes;
    int rounds = 0;
    workspace_access_t::run(*impl_->workspace, [&](scene_data_t data, cuda_body_t* bodies,
                                                   cudaStream_t stream) {
      rounds = impl_->runner.solve(scene.batch, lane_problem, poses, openings, data, bodies,
                                   stream, outcomes);
    });
    double const device = seconds_since(device_start);

    // The FP64 evaluation of every final grasp decides its result.
    auto const validation_start = refine_clock_t::now();
    std::vector<grasp_detail::grasp_layout_t> layouts;
    std::vector<std::size_t> first_lane;
    for (std::size_t k = 0, lane = 0; k < problems.size(); ++k) {
      layouts.push_back(grasp_detail::make_grasp_layout(problems[k]));
      first_lane.push_back(lane);
      std::size_t const seeds = items[item_of_problem[k]].seeds.size();
      out[item_of_problem[k]].resize(seeds);
      lane += seeds;
    }
    detail::planner_parallel_for(outcomes.size(), 0, [] { return false; }, [&](std::size_t l) {
      int const k = lane_problem[l];
      grasp_detail::grasp_lane_t lane;
      lane.grasp = unpack_grasp(outcomes[l].frame_from_grasp, outcomes[l].opening);
      lane.eval = grasp_detail::evaluate_grasp(problems[k], config, lane.grasp, layouts[k],
                                               std::numeric_limits<Scalar>::infinity());
      lane.total_iters = outcomes[l].total_iters;
      out[item_of_problem[k]][l - first_lane[k]] =
        grasp_detail::finish_grasp_lane(std::move(lane), config);
    });
    if (profile != nullptr) {
      profile->rounds = rounds;
      profile->setup_seconds = setup;
      profile->device_seconds = device;
      profile->validation_seconds = seconds_since(validation_start);
    }
    return out;
  }

  std::vector<joint_grasp_result_t> CudaGraspRefiner::solve_joint(
    std::span<joint_grasp_problem_t const> problems, grasp_generation_config_t const& config,
    cuda_grasp_refinement_profile_t* profile) {
    if (profile != nullptr) {
      *profile = {};
    }
    auto const setup_start = refine_clock_t::now();
    std::vector<joint_grasp_result_t> out(problems.size());
    joint_lanes_input_t const in = joint_lanes_input(problems, config, &out);
    if (in.grasps.empty()) {
      return out;
    }
    batch_scene_t const scene = make_batch(in.grasps, device_config(config));
    impl_->upload(scene, in.lane_problem);
    joint_solve_params_t const params = pack_joint_solve_params(config);
    double const setup = seconds_since(setup_start);

    auto const device_start = refine_clock_t::now();
    std::vector<joint_lane_outcome_t> outcomes;
    int rounds = 0;
    workspace_access_t::run(*impl_->workspace, [&](scene_data_t data, cuda_body_t* bodies,
                                                   cudaStream_t stream) {
      rounds = impl_->runner.solve_joint(scene.batch, in.lane_problem, in.joints, params,
                                         in.variables, data, bodies, stream, outcomes);
    });
    double const device = seconds_since(device_start);

    // The FP64 evaluation of every final point decides its result.
    auto const validation_start = refine_clock_t::now();
    detail::planner_parallel_for(outcomes.size(), 0, [&](std::size_t l) {
      joint_grasp_problem_t const& problem = problems[in.index[l]];
      Eigen::VectorXd variables = grasp_detail::initial_joint_variables(problem);
      for (Eigen::Index k = 0; k < variables.size(); ++k) {
        variables(k) = outcomes[l].variables[k];
      }
      out[in.index[l]] = grasp_detail::finish_joint_grasp(
        problem, config, variables, grasp_detail::evaluate_joint(problem, config, variables),
        outcomes[l].total_iters);
    });
    if (profile != nullptr) {
      profile->rounds = rounds;
      profile->setup_seconds = setup;
      profile->device_seconds = device;
      profile->validation_seconds = seconds_since(validation_start);
    }
    return out;
  }

  std::vector<grasp_simulation_result_t> CudaGraspRefiner::simulate(
    std::span<grasp_simulation_problem_t const> problems,
    grasp_simulation_config_t const& config) {
    std::vector<grasp_simulation_result_t> out(problems.size());
    std::vector<std::size_t> index;
    std::vector<grasp_problem_t> grasps;
    std::vector<int> lane_problem;
    std::vector<cuda_pose_t> poses;
    std::vector<float> openings;
    std::vector<simulation_problem_t> fixed;
    for (std::size_t i = 0; i < problems.size(); ++i) {
      grasp_simulation_problem_t const& problem = problems[i];
      if (auto invalid = grasp_detail::invalid_grasp_simulation(problem, config)) {
        out[i] = std::move(*invalid);
        continue;
      }
      lane_problem.push_back(static_cast<int>(grasps.size()));
      index.push_back(i);
      grasps.push_back(grasp_problem_t {
        .phases = {problem.phase}, .gripper = problem.gripper, .seed = problem.initial_grasp});
      poses.push_back(pack_pose(problem.initial_grasp.frame_from_grasp));
      openings.push_back(pack_scalar(problem.initial_grasp.opening));
      Vector3 const target = problem.phase.scene.body(problem.phase.target).frameFromBody().position;
      fixed.push_back(simulation_problem_t {
        .target = {pack_scalar(target.x()), pack_scalar(target.y()), pack_scalar(target.z())},
        .opening_lower = pack_scalar(problem.gripper.opening_lower),
        .opening_upper = pack_scalar(problem.gripper.opening_upper),
      });
    }
    if (grasps.empty()) {
      return out;
    }
    // The tables of simulate_grasp's validation problem; no force term.
    grasp_generation_config_t tables;
    tables.contact_margin = config.target_contact_margin;
    tables.separate_margin = config.obstacle_margin;
    tables.plane_separate_margin = config.plane_obstacle_margin;
    tables.force.enabled = false;
    batch_scene_t const scene = make_batch(
      grasps, tables,
      {pack_scalar(config.target_contact_margin), pack_scalar(config.obstacle_margin),
       pack_scalar(config.plane_obstacle_margin)});
    impl_->upload(scene, lane_problem);
    simulation_params_t const params {
      .steps = config.steps,
      .pgs_iters = config.pgs_iters,
      .dt = pack_scalar(config.dt),
      .closing_effort = pack_scalar(config.virtual_closing_effort),
      .approach_force = pack_scalar(config.virtual_approach_force),
      .damping = pack_scalar(config.damping),
      .friction = pack_scalar(config.friction),
      .error_reduction_ratio = pack_scalar(config.error_reduction_ratio),
      .active_impulse_tol = pack_scalar(config.active_impulse_tol),
      .target_margin = pack_scalar(config.target_contact_margin),
    };
    std::vector<simulation_outcome_t> outcomes;
    workspace_access_t::run(*impl_->workspace, [&](scene_data_t data, cuda_body_t* bodies,
                                                   cudaStream_t stream) {
      impl_->runner.simulate(scene.batch, lane_problem, poses, openings, fixed, params, data,
                             bodies, stream, outcomes);
    });

    // The FP64 replay of every lane's last step decides its result.
    detail::planner_parallel_for(outcomes.size(), 0, [&](std::size_t l) {
      grasp_simulation_problem_t const& problem = problems[index[l]];
      if (outcomes[l].overflow) {
        out[index[l]] = simulate_grasp(problem, config);
        return;
      }
      std::vector<grasp_t> trajectory;
      trajectory.reserve(static_cast<std::size_t>(config.steps));
      for (int step = 0; step < config.steps; ++step) {
        float const* value = outcomes[l].trajectory.data() + 8 * step;
        cuda_pose_t pose;
        std::copy(value, value + 7, pose.value);
        trajectory.push_back(unpack_grasp(pose, value[7]));
      }
      grasp_detail::vector7_t velocity;
      for (int a = 0; a < 7; ++a) {
        velocity(a) = outcomes[l].velocity[a];
      }
      out[index[l]] = grasp_detail::finish_grasp_simulation(
        problem, config, std::move(trajectory), velocity);
    });
    return out;
  }

  cuda_grasp_solvers_t make_cuda_grasp_solvers(int device) {
    struct shared_t {
      explicit shared_t(int device) : refiner(device) {
      }
      std::mutex mutex;
      CudaGraspRefiner refiner;
    };
    auto shared = std::make_shared<shared_t>(device);
    return cuda_grasp_solvers_t {
      .seeds =
        [shared](grasp_sampling_problem_t const& problem, std::vector<grasp_t> const& seeds,
                 grasp_generation_config_t const& config) {
          if (seeds.empty()) {
            return std::vector<grasp_result_t> {};
          }
          cuda_grasp_refinement_item_t const item {.problem = problem, .seeds = seeds};
          std::lock_guard lock {shared->mutex};
          return shared->refiner.refine(std::span {&item, 1}, config).front();
        },
      .simulation =
        [shared](std::vector<grasp_simulation_problem_t> const& problems,
                 grasp_simulation_config_t const& config) {
          std::lock_guard lock {shared->mutex};
          return shared->refiner.simulate(problems, config);
        },
      .joint =
        [shared](std::vector<joint_grasp_problem_t> const& problems,
                 grasp_generation_config_t const& config) {
          std::lock_guard lock {shared->mutex};
          return shared->refiner.solve_joint(problems, config);
        },
    };
  }

}  // namespace stacking_core
