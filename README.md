# stacking-core

Refactored core library for the stacking project.

The proposed [scene identification design](docs/scene-identification-design.md)
describes joint scan fitting and DSF physical validation for placed stacks.

The [GPU design](docs/gpu-design.md) and
[posegen workload baseline](benchmarks/README.md) describe the planned CUDA path
and its measured CPU reference. Optional [CUDA batch preparation](docs/gpu-design.md#implemented-cuda-infrastructure-step-2)
[GPU geometry queries](docs/gpu-design.md#implemented-gpu-geometry-queries-step-3),
[batched force graph ADMM](docs/gpu-design.md#implemented-gpu-force-graphs-step-4),
and [experimental batched pose generation](docs/gpu-design.md#experimental-batched-gpu-posegen-step-5)
are available with `STACKING_CORE_ENABLE_CUDA=ON`. The
[experimental CUDA simulation](docs/gpu-design.md#experimental-resident-simulation-rollouts)
adds batched FP32 scene rollouts with 3D/4D SubADMM contacts, integration,
warm starts, and device-side stopping metrics. Application qualification is
still pending.

Pick-and-place planning has a [GPU mode](docs/gpu-design.md#gpu-mode-pick-and-place-planning):
`configure_cuda_pick_place(config)` makes `solve_pick_place` refine grasp
seeds, simulate grasps, recover joint grasps and optimize motions as GPU
batches, each result checked in FP64 on the CPU. Without it, the CPU
algorithms run unchanged.

```python
config = backend.config
stacking_core.configure_cuda_pick_place(config)
result = stacking_core.solve_pick_place(problem, config)
```

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

## Use from CMake

After installation, consumers link only the module they need:

```cmake
find_package(stacking-core CONFIG REQUIRED)
target_link_libraries(my-core-target PRIVATE stacking-core::core)
target_link_libraries(my-simulator PRIVATE stacking-core::simulation)
target_link_libraries(my-pose-generator PRIVATE stacking-core::posegen)
target_link_libraries(my-scene-evaluator PRIVATE stacking-core::sceneid)
target_link_libraries(my-planner PRIVATE stacking-core::planner)
target_link_libraries(
  my-excavator-planner PRIVATE stacking-core::planner-excavator)
```

`stacking-core::simulation`, `stacking-core::posegen`,
`stacking-core::sceneid`, and `stacking-core::planner` each depend on
`stacking-core::core`. The convenience
target `stacking-core::stacking-core` links the general-purpose modules.

`stacking-core::planner-excavator` is an optional model-specific extension. It
is deliberately not linked by `stacking-core::planner` or the convenience
target.

## Scene identification foundation

`stacking-core::sceneid` provides a typed scene/scan problem,
`evaluate_sceneid_scan()` for a capped Huber mesh-sample fit, and
`screen_sceneid_gaps()` for a full-snapshot numerical penetration screen.
`SceneIdentifier::solve()` alternates ICP and physical proximal steps with
relative-pose consensus. Rotational disagreement uses the shortest
`Log(R_physical^T R_icp)` vector; the multiplier is stored in the trivialized
dual of scene translation and body rotation. The ICP step uses fixed-chart updates,
Huber-weighted correspondences, a trust radius, and actual-objective
acceptance. The physical step optimizes all listed stones jointly, restores
initial overlap when possible, and accepts a pose only after a fresh numerical
DSF gap screen. It re-solves 3D friction-cone forces for each trial; equilibrium
and complementarity are soft costs. The multiplier changes only after both
subproblems converge. `identified` requires pose consensus, placed-stone
inliers and pose information, final scan fit, and a full-snapshot numerical
gap screen. The lower-level
`solve_sceneid_icp_proximal()` and `solve_sceneid_physical_proximal()` take an
explicit chart seed, the other block's poses, a dual covector, and initial
coordinates.
The optional `stacking-core::sceneid-cuda` target keeps the scan and body-frame
mesh samples on the GPU. `SceneIdCudaScan(problem, config)` reuses those buffers
across `evaluate(poses)` calls and throughout `solve()`, rebuilding a spatial
hash as poses change. It returns exact nearest samples inside the outlier
cutoff; outlier match distances are infinite because their exact distance does
not affect the capped loss. Python exposes this path through `SceneIdCudaScan`
and `evaluate_sceneid_scan_cuda()`.

```python
surfaces = {
    entity: SceneIdSurface(samples_nx3[entity], body_from_surface[entity])
    for entity in placed_ids
}
problem = SceneIdProblem(
    scene=view,
    observation_frame=view.frame_id,
    observation=cloud_nx3,
    ground_entity=ground_id,
    ground_geometry=ground_geometry_id,
    placed=placed_id,
    stones=[SceneIdStone(entity, surfaces[entity]) for entity in placed_ids],
)
diagnostics = evaluate_sceneid(problem, SceneIdConfig())
proposal = SceneIdentifier(SceneIdConfig()).solve(problem)
```

`proposal.proposed_poses` is ordered like `problem.stones`, and
`proposal.proposed_scan` evaluates those final proposed poses. `snapshot` is
present only for `identified`; it copies the full input snapshot and clears
estimated stones' motion. `proposal.evidence` reports per-stone inliers,
pose information and whether a hidden stone was carried by its prior. A large
soft force residual raises `support_warning` without rejecting the snapshot.
The physical objective currently uses CPU finite
differences of the re-solved force cost, so this remains a baseline for small
scenes. The CPU scan still checks every surface sample per observed point. On a
synthetic 6,400-point, 6,400-sample workload, one CPU scan took 33.27 ms and a
reused CUDA scan took 0.27 ms per evaluation on an RTX 5060 Ti. Run
`PYTHONPATH=build-cuda/python python benchmarks/sceneid_scan.py` to reproduce
that repeated-evaluation measurement; it excludes CUDA context construction.
The gap screen uses the core narrow phase to support tilted planes;
its current contact-direction search has no convergence certificate. The
consumer still needs a short rollout and review before replanning.

## Python bindings

The optional Python package exposes immutable body models, body instances,
canonical scene snapshots, simulation configuration, contacts, and solver
statistics:

```bash
python -m pip install "setuptools>=68" wheel "nanobind>=3.0"
python -m pip install -e python --no-build-isolation
```

After changing C++ sources or bindings, rerun the second command to rebuild the
native extension used by an editable install. Updating
`python/stacking_core/__init__.py` alone does not rebuild `_native`. The editable
build stages the extension and atomically replaces the installed file so an open
application can finish using the previous binary.

The build reuses the CMake tree in `python/build/cmake` and compiles with one
job per CPU unless `CMAKE_BUILD_PARALLEL_LEVEL` is set, so a rebuild only
recompiles changed files. `--no-build-isolation` keeps the nanobind path stable
between installs; without it, pip installs nanobind into a new temporary
environment each time, which forces the bindings to recompile. Delete
`python/build/cmake` to force a clean build.

Pip builds automatically include the CUDA module when `nvcc` is on `PATH` or
`CUDACXX` specifies a CUDA compiler. Without either, they build CPU-only.
A CUDA-enabled package retains the CPU solvers; applications select the solver
at runtime. No `PYTHONPATH` override is needed after installation.

To require CUDA explicitly, or request a CPU-only build:

```bash
STACKING_CORE_ENABLE_CUDA=ON python -m pip install -e python --no-build-isolation
STACKING_CORE_ENABLE_CUDA=OFF python -m pip install -e python --no-build-isolation
```

The default is `STACKING_CORE_ENABLE_CUDA=AUTO`. CUDA builds require CMake 3.24+
and a compatible CUDA toolkit; the default CMake architecture setting targets
the local GPU. Compilation failures are reported instead of silently rebuilding
without CUDA. Check the installed package with:

```bash
python -c "import stacking_core as c; print(c.cuda_capabilities())"
```

The editable build invokes the same CMake targets as the C++ build and uses
nanobind for the native module. To build it directly with CMake, install the
Python build requirements first:

```bash
python -m pip install nanobind
cmake -S . -B build-python \
  -DSTACKING_CORE_BUILD_PYTHON=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-python --target stacking-core-python
PYTHONPATH=build-python/python python -c "import stacking_core"
```

NumPy poses use `[x, y, z, qx, qy, qz, qw]`. DSF nodes use the conventional
`N x 3` array layout. `Simulator.step()` and `step_n()` return a new
`SceneSnapshot`; they never mutate the Python-visible input scene.

## URDF models

URDF loading is part of the library, so consumers do not need a separate URDF
parser dependency:

```cpp
#include <stacking_core/io/urdf.hpp>

auto robot = stacking_core::load_urdf_model("robot.urdf");
auto const& topology = robot.kinematics();
auto const& base_body = robot.bodyModel(topology.findLink("base")->id);
```

The loader imports link inertials, fixed/revolute/prismatic/continuous joints,
mimic relationships, joint limits, and `dsf_vert` collision geometry. A root
floating joint becomes a frame-explicit root pose in `KinematicState`.

To instantiate the model into a scene, provide an explicit entity ID for every
link and call `make_urdf_scene_snapshot()`. The resulting bodies share the
loaded body models and receive their poses from forward kinematics.

## Planner

The planner is a sibling module rather than part of foundational core. Planner
algorithms consume typed problems and return structured status, solver
statistics, and diagnostics.

Inverse kinematics operates directly on a `KinematicState`, so the loaded model,
root poses, joint ordering, and target frame remain explicit:

```cpp
auto const* tool = robot.kinematics().findLink("tool");
stacking_core::KinematicState state {frame_id, robot.kinematicsPtr()};

auto ik = stacking_core::solve_inverse_kinematics(
  stacking_core::inverse_kinematics_problem_t {
    .initial_state = state,
    .link = tool->id,
    .frame_from_link = target_pose,
    .position_only = false,
  });
```

The generic solver preserves diffsim's iterative Levenberg–Marquardt behavior:
swing initialization, the hybrid translational/body-angular residual, adaptive
damping, joint-margin penalty, and stagnation exit. Position-only IK drops the
orientation residual. Excavator-specific closed-form initialization is kept
separate from this robot-independent solver.

The optional excavator extension provides the hard-coded VDK23_CX closed-form
initializer:

```cpp
#include <stacking_core/planner/excavator.hpp>

stacking_core::ExcavatorIkInitializer initializer {
  robot.kinematicsPtr(),
  excavator_chain,
};
auto seed = initializer.seed(state, target_pose);
```

The chain identifies all six joints, the end link, and the explicit
`end_from_task` transform. Construction verifies the serial topology, joint
axes, and VDK23_CX origin signature before the hard-coded DH equations can run.
A successful seed is refined by `solve_inverse_kinematics()` with
`inverse_kinematics_initialization_e::provided`. The generic planner contains
no excavator dimensions, frame corrections, or dependency on this extension.

Stable-pose generation operates on an immutable `BodyModel`. It builds one
smooth DSF envelope over the body's DSF geometries, then solves support-height
equilibria on the sphere with the same Hessian-based Riemannian trust-region
method as diffsim:

```cpp
auto stable = stacking_core::solve_stable_poses(
  stacking_core::stable_pose_problem_t {
    .body_model = robot.bodyModelPtr(target_link),
    .com_offset_body = stacking_core::Vector3::Zero(),
  },
  stacking_core::stable_pose_config_t {.sampling_level = 3});
```

Each result contains the body-frame resting direction, basin cone angle, and
body-frame support point. OBJ metadata such as `# sharpness: 60` and `# mu:` is
honored both before and inside object declarations, preserving legacy DSF
parameters during URDF loading.

Free and grasped motion planning share one robot description and optimizer,
but use distinct typed problems. The obstacle scene remains immutable; moving
link collision bodies are bound explicitly by link and entity ID:

```cpp
stacking_core::motion_robot_t motion_robot {
  .initial_state = state,
  .tool_link = tool_link,
  .link_from_tool = link_from_tool,
  .gripper_opening = opening,
  .ik_initializer = {},
  .collision_bodies = collision_links,
  .self_collision_pairs = self_collision_pairs,
};

auto free = stacking_core::solve_free_motion(
  stacking_core::free_motion_problem_t {
    .scene = obstacle_scene,
    .robot = motion_robot,
    .waypoints = {{
      .goal = stacking_core::joint_goal_t {.positions = q_goal},
      .steps = 20,
    }},
  });
```

`solve_grasped_motion()` additionally receives an `attachment_t` referencing a
body already present in the scene. It derives every carried-body pose from the
kinematic link instead of introducing a second mutable scene. Joint and
link-pose goals use the same waypoint type; link-pose goals are resolved by the
generic IK solver. A robot-specific seed can be supplied through
`ik_initializer` without coupling the planner to the optional excavator
extension.

Motion planning can optionally use legacy diffsim's PHR augmented-Lagrangian
collision enforcement (`collision_alm_enabled`). Free and grasped motion share
the same implementation: one multiplier per sampled body pair's deepest
contact, a 10% clearance penalty on all geometry features, and an outer loop
around the existing metric-preconditioned FISTA solve. Multipliers are local
to each segment/solve, so concurrent planners do not share optimization state.
`collision_penetration_clamp` enables the legacy Huber clearance penalty.
The tabletop consumer explicitly enables these controls in its `motion.yml`;
the core default remains the original fixed-penalty path.

`collision_alm_tol` controls outer-loop termination only. Final collision
margins and joint-limit checks are unchanged: unlike legacy's extra held-body
ALM allowance, it does not permit extra penetration. A path within the outer
tolerance can therefore still be rejected by the final check. Inner iteration
counts are accumulated over all outer solves.

Direct pick-and-place now retreats through the pick approach subgoal and home
before switching to the place scene. Transfer starts at the actual retreat
endpoint using the same measured attachment, preserving carried-object pose
continuity. Regrasp's intermediate routing and the simulation profiles are
unchanged by this port.

Regrasp planning composes stable-pose generation, IK, and the motion solvers.
Grasp generation stays a separate stage: callers provide scored pick-side and
place-side `grasp_candidate_t` collections, and the solver preserves each
candidate's body-relative grasp at the intermediate handoff pose:

```cpp
auto plan = stacking_core::solve_regrasp(
  stacking_core::regrasp_problem_t {
    .pick = pick_phase,
    .handoff = handoff_phase,
    .place = place_phase,
    .robot = motion_robot,
    .pick_grasps = pick_grasps.candidates,
    .place_grasps = place_grasps.candidates,
    .handoff_position = {x, y, table_height},
  });
```

Each successful candidate contains eight ordered segments: pick approach and
retreat, handoff placement and retreat, handoff approach and pickup, then place
approach and retreat. Acquire/release events identify the exact segment sample.
The two sides of the handoff are solved independently before score pairing, so
`A x B` grasp combinations require `A + B` motion-leg evaluations. Stable-face
yaw sampling and target-boundary checks remain explicit in `regrasp_config_t`.

`phase_scene_t` assigns a target role to a `SceneView`. Direct planning receives
explicit pick and place phases, while regrasp planning additionally receives a
handoff phase. Free and carried motion use separate problem types but share the
same trajectory representation. A `plan_result_t` stores self-contained
candidates and a selected index instead of duplicating the selected plan into
parallel result arrays.

Grasp-seed optimization, pick/place IK, grasp simulation refinement, direct
candidate attempts, and independent regrasp legs use an atomic work queue.
Set `direct_plan_config_t::worker_count` and
`regrasp_config_t::worker_count` to `1` for serial execution, to a positive
worker limit, or to `0` to use the available hardware concurrency. Dependent
motion segments within one candidate remain sequential. Results are collected
by candidate index and stably ranked by score, so scheduling does not define
the returned order. `plan_result_t::timings` reports wall time and workload
counts for grasp generation, simulation refinement, and trajectory
optimization.

## Simulation state evolution

`Simulator` consumes an immutable `SceneSnapshot` and returns the next owned
snapshot. It does not keep a second mutable scene internally:

```cpp
stacking_core::Simulator simulator;
auto next = simulator.step(scene, 0.01);
auto final = simulator.step_n(*next.snapshot, 0.01, 100);
```

`step_n` is exactly repeated `step`: contact detection, warm starting, solving,
and pose integration still occur at every timestep. A zero count returns an
owned copy of the input snapshot; a non-zero result reports contacts and solver
statistics from its final step. Reusing a retained snapshot is the reset
operation; call `clearWarmStart()` as well when the new state is unrelated to
the preceding contact sequence.

Mobility has explicit evolution semantics: static bodies retain pose, motion,
and mobility unchanged; kinematic bodies integrate their prescribed motion and
contribute that full known motion to relative contact velocity; dynamic bodies
receive solver-updated motion before pose integration. Linear velocity is in
the scene frame and angular velocity is in the body frame.

## DSF pose generation

`PoseGenerator` optimizes one candidate pose using the DSF force-closure
objective. Candidate, target, and boundary status are roles in a typed problem;
all referenced bodies remain in one canonical `SceneSnapshot`:

```cpp
stacking_core::PoseGenerator posegen;
auto result = posegen.solve(stacking_core::posegen_problem_t {
  .scene = scene_view,
  .candidate = candidate_id,
  .targets = target_ids,
  .boundaries = boundary_ids,
});

if (!result.solver.converged) {
  // Inspect result.solver.grad_norm and result.solver.force_solver.
}
```

The solver includes ground and multi-body contact forces, boundary reactions,
force equilibrium, target containment, and the Riemannian trust-region pose
update. The contact-force subproblem is solved by a consensus ADMM over the
force graph. A primal-dual interior-point backend and an augmented Lagrangian
backend solve the same subproblem directly over one force per contact, for
comparing the three:

```cpp
posegen_config_t config;
config.force_solver.method = stacking_core::posegen_force_solver_e::
  interior_point;  // or augmented_lagrangian
```

The graph solver remains the default. Both per-contact backends reuse the same
iteration limit and tolerances and write node forces back in the graph layout,
so results, contact forces, and the pose gradient are unchanged apart from
solver accuracy. The interior-point backend reports Newton steps in
`force_solver.iters`; the augmented Lagrangian backend reports trust-region
steps. Each tolerance bounds a different residual (the graph solver's summed
ADMM residuals, the interior point's mean complementarity gap, the augmented
Lagrangian's largest cone violation), so equal tolerances do not give equal
accuracy.

The augmented Lagrangian backend minimizes the Powell-Hestenes-Rockafellar
function of the friction cones with a trust-region Newton method, taking steps
from truncated conjugate gradient. The trust region is scaled by the Newton
matrix's per-contact diagonal blocks: unscaled, the smoothed cone's stiff
tangential curvature near sticking caps the step along the soft normal
direction, and cold starts on deep stacks stall. It warm-starts each contact
from the previous force and cone multiplier matched to it.

Two contacts couple only when they share a body, so the condensed Newton matrix
inherits that sparsity: a contact chain gives a block-tridiagonal system. The
pattern is fixed for a given contact set, so it is analyzed once per solve and
only the per-contact diagonal blocks are rewritten between Newton steps. Consecutive solves reuse immutable scene contacts and force-graph warm
state when only the candidate pose changes; scene or contact-defining
configuration changes invalidate that cache. Warm starting is what makes the
graph solver fast here: a pose optimization calls the force solve tens of
times on a slightly perturbed problem, and the graph solver amortizes across
those calls in a way an interior-point method cannot. The result reports outer and
force-solver convergence, residuals, objective evaluations, and scene-graph
reuse counts.

The implementation is numerically checked against diffsim for ground-only,
ordinary stacking, target-containment, and multi-contact cases. Boundary
behavior uses the intended contact-frame normal column, correcting diffsim's
invalid `col(-1)` cone-gradient access, and the cone KKT force gradient is
divided by the smoothed tangential magnitude rather than by one built from a
tangent and the normal. Both corrections only move contacts that carry
tangential load. Default objective values follow the `stacking-planner` and
`stacking-tabletop` workflows where those agree (`eps_target`, `k_potential`);
parameters those projects set per robot scale, such as `eps_gap`, `eps_comp`,
`k_box`, and `w_box`, keep their scale-neutral values and remain the consumer's
choice.

The pose height preference is `k_potential * gravity * z` in both CPU and CUDA
pose generation. It is independent of candidate mass and scene mean mass;
physical mass normalization in the contact-force solve is separate.

The force-solver tolerance is tighter than diffsim's, at `tol_abs = 1e-4`.
Contact forces feed the pose gradient directly, and at diffsim's `1e-3` they
carry percent-level error, which the trust region then spends iterations
chasing. The trust-region tolerance stays at diffsim's `1e-8` rather than the
`1e-12` both consumers use: `1e-12` exits only when the trust region collapses,
which an accurate gradient does not cause, so the two settings have to be
chosen together. Measured over contact chains of 1-64 bodies and rows of 2-6
contacts, the pair is faster than either the legacy or the all-tight
combination and leaves no scene at its outer iteration limit.

### Robustness to disturbances

With `objective.k_robust > 0`, posegen also scores the pose against four
disturbance load cases that push the candidate horizontally by
`robust_load` times its weight along +x, -x, +y, and -y, which is equivalent to
tilting gravity by `atan(robust_load)`. Each case solves its own contact
forces over the whole contact component, so placed bodies can redistribute
load as they would physically. `k_robust` in [0, 1] is the share of the force
terms (`c_feq + c_comp + c_reg`) given to the cases: the objective uses
`1 - k_robust` times the nominal terms plus `k_robust` times the case mean, so
force balance keeps its weight relative to the penetration, target and other
terms. Without candidate contacts every case equals the nominal, which then
keeps its full weight. The gradient adds the matching envelope terms.
`PosegenResult.net_wrench` reports per-body residual force and torque, including
gravity, in the native mean-mass-normalized units (as for `contact_force`).
Applications restore physical units and normalize these residuals for scoring;
`PosegenResult` does not expose aggregate `c_feq` or `c_feq_robust` costs. The
force problem is convex in the load, so a pose that balances the four vertex
cases also balances every horizontal push inside their square. Sharing one
set of contact forces across the cases would instead reduce to balancing their
mean, the nominal load.

Each case starts from the new nominal solution plus its own offset from the
nominal at the previous evaluation, matched contact by contact like the
nominal warm start: a pose step moves the nominal and disturbed solutions
alike, so a case needs 0.3-0.6 of the nominal ADMM iterations. The CUDA backend
solves the cases as extra force-solver slots after the nominal solve, in one
batched pass, and allocates their buffers on the first robust solve. On the
frozen `excavator-recorded22` workload, enabling it in all four continuation
stages costs 2.3x on the CPU and 1.8x on a 256-scene CUDA batch; enabling it
in the final stage only costs 1.45x and 1.3x. The second CUDA pass adds
latency, so batches below about 128 scenes, which are latency-bound, pay
relatively more.

The point-cloud posegen variant and the deprecated `poseinit` module are not
part of stacking-core.

### Excavator Python IK initialization

`configure_excavator_ik(robot, joint_names, end_link, end_from_tool)` installs
an owned native seed callback on `MotionRobot`. Supply the six ordered swing,
boom, arm, bucket, tilt, and rotate joint names, the final moving link, and its
fixed transform to `robot.tool_link`. `excavator_ik_seed(robot, frame_from_tool)`
returns a seed or `None` for an unreachable request. Motion solving refines the
seed with the configured generic IK solver. The callback holds the model alive
and runs without Python callbacks in native worker threads.

The optional excavator extension accepts the original reference chain and the
commissioned stacking-planner VDK23 chain (calibrated bucket and wrist zero
orientations). It rejects other geometry. The Python module links this
extension; the generic C++ planner remains independent of it.
