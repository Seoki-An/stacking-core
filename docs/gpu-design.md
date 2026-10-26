# GPU parallel pose generation and simulation

This proposal adds an optional CUDA execution path to stacking-core, starting
with batches of independent posegen problems and extending to simulation
rollouts. The target machine has an RTX 5060 Ti with 16 GB of VRAM. The central
design is to keep geometry, collision features, force iterations, objective
derivatives, and pose iterations on the device for an entire batch. MCTS
selection and backpropagation stay in stacking-apps.

The architecture is feasible without changing the mathematical decomposition:
posegen already has independent body updates reduced to 6×6 systems, local
contact projections, and a six-variable outer optimization. The main work is
making data contiguous, preserving numerical behavior, and executing the whole
evaluation pipeline with bounded storage. Hundreds of jobs are a throughput
target, not an established speedup or a requirement to wait for a full batch.

The implementation now includes experimental batched GPU posegen and simulation
rollouts with 3D/4D/6D SubADMM contacts. Application simulation qualification remains
pending. Later sections record implemented stages and measured
limitations separately from the original proposal. The original design is based on the local
stacking-core checkout at `65b81bd`, stacking-apps, and
`~/workspace/learn_cuda/cuDSF_legacy`. Capacity examples and kernel assignments
below are proposed starting points; performance and production precision still
require measurement.

## What the existing code establishes

| Area | Current behavior | Consequence for CUDA |
| --- | --- | --- |
| Pose problem | One candidate body; targets and boundaries are solve roles | Parallelize across candidates; each outer problem has six variables |
| Force graph | Body-local force copies, pair consensus, smoothed cone projection | Parallel contact and body phases with synchronization between phases |
| Body update | Woodbury reduction to a 6×6 LU solve | No need to pad and factor a dense matrix over all contact forces |
| Objective | Contact derivatives, force-envelope gradient, approximate Hessian, target Hausdorff solve | A distance-only collision kernel is insufficient |
| Scene caching | Static contacts/components reused; candidate contacts rebuilt | Share immutable background work across proposals from the same scene |
| Consumer | Batched proposal generation and PMBS evaluation, currently backed by CPU workers | Replace the evaluator boundary while preserving scheduler behavior |
| Simulation | SubADMM with independent body systems and local 3D/4D/6D contact updates | Reuse storage and collision infrastructure with a separate solver |

The source anchors are [posegen types](../include/stacking_core/posegen/types.hpp),
[pose iteration](../src/posegen/pose_generator.cpp),
[force graph](../src/posegen/force_graph.cpp) and its shared
[graph ADMM](../src/contact_force/graph_admm.cpp),
[objective](../src/posegen/objective.cpp), and
[simulation constraint solver](../src/simulation/constraint_solver.cpp).
The `interior_point` and `augmented_lagrangian` alternatives in
[cone_qp.cpp](../src/contact_force/cone_qp.cpp) assemble a different, dense contact QP
path. The initial CUDA backend supports the existing `graph_admm` method.
An unsupported method must produce an explicit capability error or an explicit
CPU retry; it must never silently select a different force solver.

## Module and ownership boundaries

Keep `SceneSnapshot`, entity IDs, transforms, body models, and the Geometry
hierarchy in core. Preserve `posegen` and `simulation` as sibling modules.
Introduce optional targets with this dependency structure:

```text
stacking-core::core
  ├── stacking-core::posegen
  ├── stacking-core::simulation
  └── stacking-core::cuda
        ├── stacking-core::posegen-cuda     also uses posegen types
        ├── stacking-core::simulation-cuda  also uses simulation types
        └── stacking-core::planner-cuda     also uses planner types
```

Proposed implementation locations are `src/cuda`, `src/posegen/cuda`, and
`src/simulation/cuda`; shared device math is private implementation code.
`stacking-core::cuda` supplies model packing, device allocation, collision
kernels, and small matrix operations. Generic planner targets acquire no CUDA
or robot-specific dependency; GPU grasp refinement lives in the optional
`stacking-core::planner-cuda` target, which depends on the planner. The existing CPU targets remain usable without
a CUDA toolkit.

A `CudaContext` owns the device, streams, model cache, and bounded workspaces.
`CudaPoseGenerator` and later `CudaSimulator` have typed problem and result
interfaces. CUDA headers and pointer types stay out of foundational public
headers. No string-selected GPU scene class is introduced.

Device arrays are an execution representation of explicitly identified input
snapshots. They are not another authoritative scene. Each submission retains
its source snapshots/model ownership until completion, and results carry the
request ID, source scene identity, frame, and entity mapping. A simulation
result contains explicit updated state. Consumers materialize or apply it to
create a new canonical snapshot. Device-resident results may feed another
solver through typed, lifetime-checked views of that same explicit state.

Use two different kinds of cache:

- An immutable model cache stores DSF nodes, sharpness, epsilon, local geometry
  transforms, material data, bounds, mass, inertia, and geometry tags. Models
  shared by many branches are uploaded once. Cache keys must include object
  ownership/content identity; numeric model IDs alone do not establish equality.
- A prepared scene cache stores body/model mappings, poses, static contacts,
  and background contact components. Its identity includes frame, entity
  ordering, non-candidate poses/mobility, solve roles, and contact configuration.
  Simulation creates a new version when state changes. Warm forces, duals,
  penalty parameters, and trial poses always belong to an individual job.

Geometry preparation can ignore unchanged motion; simulation dynamics cannot.
Key any cached dynamics/contact-error data by the explicit snapshot version
including body and kinematic motion, timestep, and simulation configuration.
Never reuse dynamics merely because geometry poses are unchanged.

Sharing a scene topology does not imply sharing a solved force state. Candidate
contact changes alter the equilibrium of the connected background component.
The CPU objective already computes touched components; preserve that rule and
its mass normalization and treatment of nodes without contacts.

## Batch contract and bounded storage

The scheduling unit is one posegen problem: a scene reference, candidate,
targets, boundaries, initial pose, and configuration. A batch can mix different
scenes and candidate models. Group compatible jobs internally by capacity and
kernel requirements; restore their original request order on return.

An illustrative API shape is:

```cpp
struct posegen_batch_item_t {
  std::uint64_t request_id;
  posegen_problem_t problem;
  posegen_config_t config;
};

// Proposed types and methods; not existing API.
class CudaPoseGenerator {
public:
  posegen_batch_result_t solve_batch(
    std::span<posegen_batch_item_t const> items);
};
```

Return compact arrays for optimal poses, objective components, iteration counts,
residuals, maximum net-wrench L1 norm, and status. Full contact/wrench
diagnostics are materialized only
when requested by a caller. Preserve the same underlying per-entity semantics
as `posegen_result_t`; avoid constructing Python dictionaries for every trial
objective evaluation. The Python entry point releases the GIL for the complete
batch. One GPU executor replaces a pool of independent GPU-owning Python workers.

Each result distinguishes execution errors from numerical termination:
capacity overflow, unsupported input, nonfinite arithmetic, or factorization
failure invalidate an evaluation; outer iteration limit and inner force
nonconvergence are separately reported. The application applies its acceptance
policy using both solver diagnostics and physical metrics. A trust-region
radius reaching its lower limit is not proof of physical feasibility.

Use counts and masks within preallocated arrays:

| Bound | Meaning | Why it is separate |
| --- | --- | --- |
| `batch_capacity` | Resident independent jobs | Controls workspace allocation and throughput |
| `body_capacity` | Bodies in a job, including targets/boundaries | Bounds body state and indexing |
| `geometry_capacity` | Total geometry instances in a job | Compound bodies can have several DSFs |
| `pair_capacity` | Retained broad/middle-phase geometry pairs | Can greatly exceed active contacts |
| `contact_capacity` | Ground and pair force factors | Bounds physical constraint storage |
| `incidence_capacity` | Body-local copies of force factors | Ground has one copy; a pair has two |
| DSF node buckets | Nodes per immutable geometry | Controls support evaluation work |

Targets use indices into the bounded body list. Geometry instances use offsets
into that body's geometry list. Body-to-contact adjacency uses offsets into a
bounded incidence array, with `I = C_ground + 2 C_pair <= 2 C`. This avoids a
second independent maximum degree and a large `[body][max_degree]` allocation.
The solve matrix remains 6×6 even when degree varies. A warp loops over its
body's incidence range; padding is required for storage and scheduling, not for
a dense contact-space factorization.

For a first capacity experiment, use the following two profiles, then replace
the values with measured high-water marks from representative searches:

| Proposed profile | Bodies | Geometry instances | Retained pairs | Contacts | Incidences |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 32 | 128 | 4096 | 512 | 1024 |
| Medium | 64 | 256 | 16384 | 1024 | 2048 |

The [recorded 22-stone excavator capture](../benchmarks/README.md#recorded-twenty-two-stone-excavator-workload)
uses the exact committed poses from `excavator_test_30.stack`, checkpoint 22.
It reaches 24 bodies including the candidate and target, 61 geometry instances,
538 retained pairs, 96 contacts, and 175 incidences, fitting Small with eight
body slots remaining. Its CPU replay measures 4.762 s serial and 0.637 s with
12 workers for 64 proposals / 256 native stages. Force solution and collision
account for 51.2% and 40.7% of separately profiled objective time, respectively.
This provides recorded-scene evidence alongside the synthetic stress cases;
it is not a production upper bound.

The [30-stone excavator stress capture](../benchmarks/README.md#thirty-stone-excavator-workload)
uses 32 bodies including the candidate and target, 88 geometry instances, up to
991 retained pairs, 102 contacts, and 188 incidences. It fits Small exactly at
the body limit. After committing another placement, the next solve needs 33
bodies; descendant jobs must select Medium or use the overflow fallback.
This scene extends a recorded 26-stone state with four unvalidated posegen
placements, so it is capacity evidence rather than a successful 30-stone run.

These are benchmark inputs, not guaranteed scene limits. In the current
stacking-apps inventory assets, tabletop DSF components have 12–30 nodes and
excavator components have 12–48 nodes. Buckets of 32 and 64 nodes cover those
components. The public DSF type remains unrestricted; larger models use
lane-strided tiles or an explicitly unsupported-capacity result. Full scenes
can also include geometry beyond the inventory catalog. Asset parsing is in
[assets.py](../../stacking-apps/packages/stacking-common/src/stacking_common/assets.py).

Every append checks capacity before writing. Overflow marks that job and the
overflowed resource, prevents a partial contact set from being reported as a
valid solve, and allows the scheduler to rerun it in a larger workspace or on
CPU. Never drop contacts or truncate geometry to meet a cap. Splitting an
oversized batch into smaller batches solves memory pressure; it does not solve
an oversized individual scene.

Inactive slots must make no numerical contribution. In particular, do not
project a padded force with the nonzero `eps_cone` component, count padded
bodies in mass normalization, or allow padded DSF nodes to contribute when
sharpness is two. Mask loads before indexing and provide finite neutral values
for any padded small-system operation. Reductions, convergence, and beta
updates exclude inactive slots.

Use structure-of-arrays geometry and contact storage, with the contiguous
dimension matched to kernel ownership: DSF nodes for a contact warp, force
incidences for a body warp. Keep 6×6 blocks compact per body/job. No device-side
maps, shared pointers, dynamic Eigen matrices, or heap allocation occur inside
iteration loops. Stable logical entity/geometry/contact keys map to packed
indices; packing may change without changing identity.

## Device execution of posegen

```mermaid
flowchart TD
    A[Pack jobs and reuse prepared backgrounds] --> B[Candidate bounds and pair selection]
    B --> C[DSF contacts and pose derivatives]
    C --> D[Select reachable components and assemble force graph]
    D --> E[Contact consensus and RHS]
    E --> F[Independent body 6 by 6 solves]
    F --> G[Cone projection and dual updates]
    G --> H[Per job residuals and beta update]
    H -->|active force solve| E
    H -->|force solve finished| I[Objective gradient and Hessian]
    I --> J[Pose trust region step and trial acceptance]
    J -->|active pose solve| B
    J -->|finished| K[Compact results or simulation input]
```

The diagram abbreviates the trust-region state machine: the initial evaluation
creates the current objective; subsequent evaluations belong to a trial pose,
which is accepted or rejected against that saved current objective.

### Lower force solve

Preserve the current graph ADMM splitting and update order. For body `i`, let
`J_i` be its `3 d_i × 6` stacked contact Jacobian, `W_i` the wrench weight
(`0` for a boundary), and `D_i` the diagonal regularization, complementarity,
and ADMM penalties. The body system is

```text
(D_i + J_i W_i J_iᵀ) f_i = r_i
S_i = I₆ + W_i J_iᵀ D_i⁻¹ J_i
f_i = D_i⁻¹ r_i - D_i⁻¹ J_i S_i⁻¹ W_i J_iᵀ D_i⁻¹ r_i
```

A [step-by-step Woodbury derivation](woodbury-force-solve.md) explains why
the force vector still has `3 d_i` entries while only the factorization is 6×6.

This is already implemented by
[`solve_contact_graph_admm`](../src/contact_force/graph_admm.cpp), which
`ForceGraph::solve_graph_admm` calls. Keep its
6×6 pivoted LU formulation initially: `S_i` is not generally symmetric, so
replacing it with Cholesky without reformulating the system would be wrong.
The diagonal and factorization are reused until geometry, objective weights,
active incidence structure, or beta changes. A beta update invalidates the
factors of that job only.

Map one warp to a body update and one thread or small lane group to each
contact update. Use separate kernels as the initial implementation:

1. Contacts read previous force/dual values and compute pair consensus,
   incidence RHS, and diagonal penalties.
2. Bodies gather their incidences, assemble/refactor when necessary, solve the
   6×6 systems, and write their own force copies.
3. Contacts read completed body forces, project the expanded four-component
   variable, and update cone and consensus duals.
4. Reduce residuals and scales separately for each job, update its two beta
   values at the configured interval, and freeze converged jobs.

Incidence ownership removes write races; no contact coloring is needed for
this splitting. Synchronization between phases is essential. Parallelizing
each phase does not make consecutive ADMM iterations independent.

Retain the smoothed constraint
`sqrt(f_t1² + f_t2² + eps_cone²) <= friction * f_n`, including its embedding
`[f_t1, f_t2, eps_cone, f_n]`, pair-copy regularization, and candidate-only
complementarity terms. Match CPU residual definitions and unscaled dual/beta
semantics. Report nonconvergence instead of treating the iteration cap as
success. Keep a fast explicit zero-force path when the force objective is off.

After this implementation agrees with CPU, benchmark a block per small force
graph that executes several ADMM sweeps with block barriers. That is an
optimization for selected capacity buckets, not an initial requirement. A
graph spanning multiple blocks still needs valid grid-wide phase boundaries;
ordinary block barriers cannot provide them.

### Collision and target terms

Reuse cuDSF's warp-per-geometry-pair layout and cooperative support reductions.
Within a warp, lanes process nodes, reduce support statistics, and cooperate
on the tiny sphere trust-region problem. A 64-node geometry needs two
lane-strided samples per lane. Different pairs and jobs run independently;
direction iterations within one pair remain sequential. Full-mask shuffles
require full-warp participation, including masked padding lanes.

Use stacking-core's current DSF and collision equations as the reference:

- Compose `frame_from_body` with `body_from_geometry`, including the local
  center offset produced by DSF construction.
- Preserve maximum-projection normalization before exponentiation, epsilon
  thresholding, and degenerate-support behavior.
- Return both witness points, normal, signed gap, iteration/residual status,
  and required derivatives. Preserve scene-frame translations and body-frame
  right-rotation perturbations.
- Port the implicit 3×3 derivative solve from `compute_diffable_contact`, using
  a checked small solve rather than an explicit matrix inverse. Ill-conditioned
  derivatives produce a diagnostic/retry result.
- Port target Hausdorff optimization, box/ground support terms, and compound
  body support selection as well. They are part of each objective evaluation.

cuDSF's
[warp kernel](../../../learn_cuda/cuDSF_legacy/src/implementations/device/dsf32_collision_detection_warp.cu)
is a useful scheduling reference, but its result contract lacks pose
derivatives. Its
[small QP code](../../../learn_cuda/cuDSF_legacy/include/implementations/device/make_small_QP_warp.cuh)
also uses `-n·(s1+s2)` for sphere curvature where core uses
`-n·(s1-s2)`. That discrepancy is documented in its
[legacy findings](../../../learn_cuda/cuDSF_legacy/docs/lessons/00-setup-and-findings.md).
Do not copy that formula or its raw-power support arithmetic.

Start broad/middle phase with bounded body/geometry pair tests, matching the
current all-pairs CPU approach and its margins. Prepare background pairs once;
at each pose evaluation only candidate poses/bounds and candidate pair tests
change. Preserve the candidate-in-second-position convention expected by the
objective regardless of numeric entity ID ordering. Keep geometry identity
when a body contains multiple DSFs. Stable compaction order makes warm-start
matching and regression comparisons easier.

Posegen currently uses DSF–DSF features and an analytical ground support term;
targets contribute through Hausdorff terms, not physical force contacts.
Preserve these semantics. Add plane–DSF and the remaining supported geometry
dispatches when enabling full simulation scenes. Until supported, such
simulation inputs must be explicitly rejected or routed to CPU.

### Objective and upper pose solve

The CPU objective differentiates the optimized force value using contact
derivatives and cone multipliers; it does not differentiate through all ADMM
iterations. Preserve that envelope/KKT calculation, including the contact
normal term. An unconverged force solve makes this gradient less reliable;
GPU execution must retain the diagnostics and accuracy needed by the outer
method. Porting ADMM alone while recomputing derivatives on CPU would leave a
synchronization point inside every objective evaluation.

Parallelize contact, body, and target contributions and reduce into one scalar
objective, one six-vector gradient, and one 6×6 Hessian per job. The upper
trust-region step and transported quasi-Newton update fit in a warp; there is
little reason to create a large global solve. Preserve the truncated conjugate
gradient step, right quaternion update, radius policy, and acceptance logic.

Maintain separate current and trial objective/pose records. A rejected trial
cannot overwrite the accepted result. Force warm starts may be retained as
scratch from the last evaluated trial, as in the CPU implementation, but must
be matched to the next contact set. Use pair/geometry identity and witness
proximity; reset vanished, incompatible, or unmatched contact state. A reused
batch slot must never inherit a different request's state.

The iteration budgets are fixed maxima, while each job owns its convergence,
radius, beta, and active mask. One difficult candidate must not change another
candidate's stopping rule. Refill/compact jobs between safe execution chunks,
not halfway through a force sweep or trial evaluation.

Begin with ordinary stream-ordered kernels for correctness. Then capture
repeated phase sequences in CUDA Graphs. CUDA supports device-evaluated
conditional graph loops, which can later keep iteration control on device;
fixed chunks with active masks are a simpler first graph implementation.
Only a batch completion flag need cross to the host between chunks. Avoid
copies of full intermediate contacts or matrices and avoid
`cudaDeviceSynchronize()` inside loops. See NVIDIA's
[CUDA Graphs documentation](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html).

## RTX 5060 Ti and numerical precision

Local inspection reports 16,311 MiB of GPU memory, driver 580.178.04, and
CUDA toolkit 13.0.88 with `sm_120` compiler support. NVIDIA lists the RTX 5060 Ti
as compute capability 12.0 in its
[GPU table](https://developer.nvidia.com/cuda/gpus). Build the CUDA targets for
`sm_120`; keep target architecture an explicit build setting. Enable CUDA
language/toolkit discovery only under `STACKING_CORE_ENABLE_CUDA`
option. Check the CMake/toolkit requirements for that branch rather than
assuming the current CMake 3.16 minimum covers the new integration.

Keep the canonical CPU `Scalar = double`. CUDA storage, query inputs/results,
and numerical kernels use FP32, following cuDSF_legacy's per-lane node ownership
and lane-0 direction updates. Compare against CPU using declared FP32 tolerances
and report unresolved geometry explicitly. The initial FP64 prototype is retained
only as historical benchmark evidence; it is not a selectable runtime backend.
Do not assume tensor-core acceleration is useful for irregular 3×3 and 6×6
systems. Do not enable fast math before validating support and derivative
accuracy.

This matters because stacking-apps tightens its outer tolerance to `1e-8` in
the last continuation stage, while its force tolerances are `1e-3` absolute and
`1e-4` relative. An FP32 implementation cannot simply promise the same strict
outer convergence. Compare actual contact gaps, force residuals, objective
gradients, final poses, and accepted actions. Any revised tolerance profile is
a separate, measured numerical policy. During rollout, difficult or borderline
jobs can receive an explicit CPU/FP64 retry, whose cost is included in timings.

Memory is more likely to be governed by contacts and derivatives than poses.
For illustration, storing six 3×6 Jacobian derivatives at both endpoints of
512 contacts for 256 jobs uses
`256 * 512 * 2 * 6 * 3 * 6 * 4 = 108 MiB` in FP32, before all other arrays.
FP64 doubles that amount. Posegen only needs these derivatives on
candidate-connected factors; reduce them promptly and reuse scratch storage.
Full pair counts, double buffering, graph scratch, force incidences, and
simulation states must be included in the allocator's byte estimate.

Try batch sizes 32, 64, 128, 256, and 512; choose by measured latency,
throughput, and memory high-water mark. The memory budget uses available
device memory with headroom for graphics and other processes. Sharing the
immutable model registry and prepared backgrounds is essential. Memory fitting
in 16 GB does not establish good occupancy or search quality.

## Integration with stacking-apps and MCTS

The consumer already separates generation, evaluation, and tree scheduling.
Its default generation batch is 32, evaluation batch is 12, and root CEM
population is 96. These are current CPU workflow settings, not GPU capacity
limits. Keep PMBS selection, pending reservations, random sampling policy, and
backpropagation in stacking-apps. Submit independent candidate/scene jobs to
the native evaluator and return results with stable request IDs.

The direct seams are
[generation and evaluation contracts](../../stacking-apps/packages/stacking-common/src/stacking_common/search/contracts.py)
and the [native pose adapter](../../stacking-apps/packages/stacking-common/src/stacking_common/actions/core_solver.py).
The current profile whitelist has no force-method field and inherits core's
default. The new adapter must explicitly select/validate `graph_admm`, or extend
that typed profile schema, rather than rely on a future default staying fixed.

The existing proposal builder runs four sequential continuation stages at
times `0, 1/3, 2/3, 1`, with outer iteration limits `50, 50, 50, 75` and
candidate-specific gap feedback affecting later stage weights. Preserve these
dependencies. Different candidates can run concurrently, but one candidate's
stages cannot be treated as four independent solves. Initially batch each
stage across candidates; eventually keep poses and warm states resident between
stages through explicit result handles. Supply stage configurations from the
consumer, without hard-coding its policy into core.

Batch across the ready frontier, not just one node's proposals. Preserve the
distinction between many seeds of one scene and many different MCTS branch
states. Share preparation for identical backgrounds, and maintain independent
state for descendants. An action creating the next rollout state is a causal
dependency; parallelism comes from other ready branches and independent
rollouts. Use the existing pending-work accounting to avoid duplicate selection.
The current [MCTS design](../../stacking-apps/docs/mcts-batching.md) uses
`d_s = 0`: it performs leaf evaluation and bootstrap without additional random
MCTS rollouts. Its ready work consists of proposal jobs and the scheduled
short/long physical transitions; extra rollout jobs must not be assumed.

Do not immediately increase PMBS's logical evaluation batch to hundreds.
First aggregate the work it already exposes into GPU microbatches. Then measure
larger selection batches under equal wall-clock search budgets: they delay
backpropagation and can reduce search efficiency. Flush a partially filled
batch when it is the only ready work or a deadline requires it. Mark unfinished
work separately from rejected placements so timeouts do not become fabricated
physics results.

The eventual evaluator is:

```text
CPU PMBS selects ready jobs
  → GPU posegen continuation stages
  → GPU filtering and explicit candidate state updates
  → GPU simulation at the fidelity requested by the scheduler
  → compact scores and final states for tree updates
  → scheduled final validation
```

Honor long root-candidate validation before descendant search as well as
short transitions and final validation; current profiles enable root validation.
Keep post-simulation drift, displacement of existing bodies, stability, and
other current acceptance checks. A GPU force solve is not a substitute for
simulation validation. Also preserve the application's equilibrium metric:
it uses the maximum per-body net-wrench L1 norm divided by maximum inventory
body mass, not native `c_feq`. Tabletop requires convergence by default and
limits gap to 0.003 m; excavator allows nonconvergence and limits gap to 0.005 m.
Both use an equilibrium threshold of one. Keep convergence, feasibility, and
execution failure separate, and materialize the final contact diagnostics the
consumer currently records. Once native evaluation is faster, Python proposal
sampling, containment, scoremaps, and result construction may become the next
limits; profile them before porting more application logic.

Existing recorded consumer measurements are evidence of workload dependence,
not measurements of this design. An earlier empty-stack profile spent 0.27 s
of worker-batched wall time building 288 proposals, including 1,152 native
stage solves and filters; individual native call times summed to 1.64 s. See
the [bottleneck profile](../../stacking-apps/docs/excavator-mcts-bottlenecks.md).
A subsequent profile after CPU caching improvements measured 5.01 s total
empty-stack search and 62.97 s for a ten-body, depth-three workload, where
simulation was the larger opportunity. These are separate measurements from
specific revisions. Reproduce them on the current core before claiming a
speedup. The later measurements are documented in
[scoremap and GPU benchmarks](../../stacking-apps/docs/excavator-scoremap-and-gpu.md)
and [excavator-scoremap-cache.json](../../stacking-apps/docs/benchmarks/excavator-scoremap-cache.json).
The existing [PMBS benchmark](../../stacking-apps/docs/excavator-mcts-pmbs-benchmark.md)
also distinguishes scheduler gains from native solver acceleration.

## Simulation extension

The matching paper is *GPU-Accelerated Subsystem-Based ADMM for Large-Scale
Interactive Simulation*, listed by the authors as ICRA 2025, rather than
ICRA 2026: [publication list](https://inrol.github.io/crisp/docs/publications/),
[paper DOI](https://doi.org/10.1109/ICRA55743.2025.11128665).
Their [solver documentation](https://inrol.github.io/crisp/docs/contact-solvers/)
describes the subsystem split into dynamics and local constraint updates.
The full user-supplied paper was reviewed on 2026-10-02 (Sections II–III,
Figures 2–5). It uses fixed six-DoF body subsystems, separate body/contact
kernels, contact-parallel atomic matrix/RHS assembly, and structure-of-arrays
storage (21 entries per symmetric body matrix). Our initial CUDA implementation
was a port of stacking-core's CPU solver, before that full-paper review.

The numerical methods are related but not identical. The paper initializes
per-body weights as `beta_i = M * trace(A_i) / trace(C_i) + c` and periodically
multiplies them by a clamped primal/dual residual ratio. Stacking-core uses
contact row scaling and one beta per environment, updated using a square root
of normalized residual ratios. Its residual definitions and update ordering
also differ. The optimizations below retain stacking-core's tested equations;
the paper's penalty rule must not be substituted without separate numerical
validation. Paper timings on an RTX 4080 are not predictions for our batched
RTX 5060 Ti workload.

For each independent simulation environment, keep body state and warm contact
state on device over all timesteps. A timestep performs:

1. Body dynamics and collision detection; build 3D/4D/6D contact data and adjacency.
2. Assemble and factor each dynamic body's
   `A_i + beta * sum(Jbar_eiᵀ Jbar_ei)` 6×6 system, where
   `A_i = (1 + dt * damping) * M_physical_i` is the effective dynamics matrix
   and `Jbar_ei = S_e * J_ei` includes the solver's row scaling.
3. Repeat local contact impulse projection, body RHS gather/velocity solve,
   auxiliary updates, and per-environment residual/beta updates.
4. Integrate frame-explicit positions and body-angular orientations.
5. Update rollout stopping/acceptance metrics and continue active environments.

Parallelize environments, bodies, and contacts. Timesteps within one rollout
remain sequential. Replace contact-to-body scatter writes with incidence
gathers, so body solves own their outputs and no graph coloring is required.
Initially rebuild factors every timestep. Reuse them within a timestep only
while the effective dynamics matrix, scaled Jacobians, and beta are unchanged.

Share device storage, collision, adjacency, small-matrix math, reductions, and
allocation infrastructure with posegen. Keep the mathematical solvers distinct:
simulation's 3D projector holds the positive normal impulse and clamps tangent
impulse; posegen projects a smoothed cone embedding. Substituting one projector
for the other changes the problem.

Preserve simulation's residual ordering, two-sweep cold-start guard, timestep
scaling, static/kinematic motion contributions, warm-contact identity, and beta
rescaling `y = beta_new / beta_old * (y + lambda) - lambda`. The existing
[SubADMM notes and regressions](../test/simulation/SUBADMM.md) document these
requirements and conditioning limits. GPU throughput does not cure a poorly
conditioned contact graph that reaches its iteration cap.

Implement 3D friction first, then 4D limit-surface contacts. The latter also
requires DSF curvature, 2×2 eigensolves, torsional-friction computation including
the complete elliptic integral, and the current bounded projection solve.
Use the existing [patch estimation](../src/simulation/simulator.cpp) and
[limit surface model](../src/core/contact/limit_surface_4d.cpp). cuDSF does not
supply those pieces. Do not report production simulation coverage until the
contact model required by the consumer is supported.

The consumer needs native execution of complete simulation phases, not only
a batched single-step function. Its
[physics backend](../../stacking-apps/packages/stacking-common/src/stacking_common/environment/core_backend.py)
first settles a candidate with existing bodies static, then resets velocities
and performs structural validation with the requested active/frozen bodies.
Settling currently runs 400 steps of 0.01 s. Structural validation checks
energy, motion, and quiet-step termination through Python step loops. Move
those reductions and per-environment active masks into native/device execution;
return final state, metrics, and requested trajectory samples. Preserve phase
transitions and explicit velocity resets, and clear warm state between unrelated
branches. Do not copy every body pose and velocity to Python at every timestep.

## Implemented CUDA simulation constraints (Step 7)

The optional exported target `stacking-core::simulation-cuda` now provides
[`CudaConstraintSolver`](../include/stacking_core/simulation/cuda_constraint_solver.hpp).
It solves batches of frozen 3D hard-contact graphs in FP32, independently of
posegen. It is the constraint-solve foundation for simulation, not a timestep or
rollout API. CPU simulation remains available with its existing behavior.

Each input supplies effective body dynamics matrices and momenta, contact
Jacobians, contact errors, friction, solver configuration and dynamics scale.
Jacobians already include the timestep and map frame-linear/body-angular
velocities to contact tangents and normal. Static or kinematic velocity terms
must already be included in the contact error, matching CPU assembly. The
projector preserves positive normal impulse and clamps the tangent magnitude;
it does not use posegen's cone projector. Only 3D hard contacts are represented
by this API; it cannot silently accept 4D or arbitrary soft factors.

One 128-thread block owns an environment throughout its solve. Contacts are
projected in parallel; four warps process bodies using ordered incidence
gathers and cached 6×6 Cholesky factors. Triangular scratch is in shared memory.
Each complete sweep updates auxiliaries, computes unscaled residuals, checks
convergence/stagnation and adapts beta on-device. The CPU two-sweep guard and
beta conversion order are preserved. Environments stop independently, with no
host polling between sweeps. Contact fields use 32-contact tiles with adjacent
lanes accessing adjacent words. Bodies with more than four incidences use four
groups of eight lanes to compute RHS contributions concurrently, then accumulate
those contributions in their original order. Short incidence lists use the
simple six-lane gather. Neither path changes the dot-product or accumulation
order.

Host packing and transfers use the maximum admitted body/contact/incidence
counts in the submitted batch, with contacts rounded up to a tile. Configured
capacities remain admission limits and device allocation limits; they no longer
force every small batch to upload/download all unused capacity. Rejected jobs
remain isolated. Device buffers are reused, and explicit warm-state rules are
unchanged.

Warm multipliers, auxiliaries and beta are explicit input/output state. Callers
must preserve contact order, dynamic-side order, frames and row scaling when
reusing them. Reordered batch slots never inherit state from another request.
The frozen API has no contact-identity matcher yet. Capacity failures reject a
whole job; numerical failures return no partial state. Convergence, iteration
limit and stagnation are distinct statuses. Invalid configurations, nonsymmetric
or non-positive-definite dynamics, and malformed contacts are rejected.

Python exposes `CudaConstraintNode`, `CudaConstraintContact`,
`CudaConstraintState`, `CudaConstraintProblem`, `CudaConstraintResult`,
`CudaConstraintStatus`, and `CudaConstraintSolver`. Use
`cuda_capabilities()['simulation_constraints_3d']` to detect this component.
`simulation_solve` now identifies the experimental resident simulator described
below; the frozen-graph API itself remains 3D only.

The historical [initial benchmark](../benchmarks/results/cuda-simulation-constraints.json)
uses distinct frozen graphs with four, eight or sixteen dynamic bodies, one
warmup and three timed cold solves per backend. CPU workers are reused; GPU
time includes host packing, transfers, device solve and result download, but
neither backend includes collision detection or integration.

| Graphs | GPU (ms) | Serial CPU (ms) | 12 CPU workers (ms) |
| --- | ---: | ---: | ---: |
| 32 | 5.47 | 11.18 | 3.20 |
| 128 | 14.43 | 46.09 | 9.55 |
| 512 | 46.33 | 188.31 | 36.78 |

All these GPU graphs converge; maximum velocity difference from CPU is
1.56e-5. The 512-slot workspace uses 62,302,208 bytes. The GPU beats serial CPU
here but remains slower than twelve workers. These are foundation measurements,
not an application simulation speedup or a rollout-quality qualification.

The baseline CUDA 13 / sm_120 kernel reports 48 registers per thread, 1,784 bytes
of shared memory per block and zero stack/local allocation. All four Compute Sanitizer modes
pass. Tests cover analytical separation/sliding/moving pairs, general SPD
dynamics and angular Jacobians, adaptive and warm beta changes, free bodies,
stagnation, iteration caps, mixed/reordered batches, capacity isolation and
numerical failures. Seven selected CUDA-build tests and five CPU-only tests
pass; an installed CMake consumer links the new target successfully.

An intentionally difficult 137-contact, single-body fixture reaches an FP32
momentum residual floor near 2e-5 at a requested tolerance of 1e-6, while CPU
FP64 converges. GPU correctly reports the iteration limit, and the returned
velocity remains within 3e-5 of CPU. Solver tolerances are not relaxed to hide
this limitation. Reported residuals are independently checked against the
returned velocities and physical contact multipliers.

### Paper-informed optimization measurements

Baseline commit: `764af09` (`feat: add batched FP32 CUDA SubADMM constraint
solver`). The [optimization report](../benchmarks/results/cuda-simulation-optimization.json)
records sequential layout, assembly and execution trials before the 4D extension,
raw GPU samples and
result fingerprints. These are frozen graphs, not full simulated scenes or
application rollouts. Each graph has 4, 8 or 16 dynamic bodies; the dense variant
repeats each contact link eight times to exercise longer incidence lists.

| Workload | Graphs | Baseline GPU (ms) | Retained GPU (ms) | 12 CPU workers (ms) |
| --- | ---: | ---: | ---: | ---: |
| One contact per link | 512 | 45.05 | 10.88 | 41.13 |
| One contact per link | 2048 | 187.12 | 46.83 | 157.78 |
| Eight contacts per link | 512 | 66.36 | 28.78 | 218.97 |
| Eight contacts per link | 2048 | 256.19 | 100.15 | 860.22 |

All final graphs converge. Result fingerprints match the baseline at every
32/128/512/2048 batch size for both workloads, covering status, iterations,
residuals, beta, velocities, impulses, row scales and warm state. Maximum CPU
velocity differences remain 1.56e-5 (sparse) and 1.63e-6 (dense). The retained
kernel uses 56 registers, 1,784 shared bytes and zero stack/local allocation.
The 512-slot workspace still reserves 62,302,208 bytes; compact transfers reduce
traffic and host staging, not the configured device reservation. Separate
Nsight traces over all sparse batch sizes (including warmups) show combined
H2D/D2H traffic falling from 2,603 MB to 268 MB. Total kernel time in those
traces is 177 ms for baseline and 187 ms for the retained version: the large
sparse end-to-end gain comes from staging/transfers, not a demonstrated reduction
in sparse kernel time. The dense gather improvement is measured separately.

The alternatives were measured and removed from production code:

- Storing per-contact RHS/force products before ordered gathers preserved
  results but increased storage/transfer work and elapsed time.
- Atomic RHS/force accumulation became faster on dense graphs after compacting
  transfers, but increased the largest CPU velocity difference to 4.17e-4 at
  2048 graphs. The retained cooperative gather preserves exact baseline output.
- Separate contact/body kernels with cached 32-sweep CUDA graphs preserved
  output. They helped some small batches but offered no consistent improvement
  at 512/2048 graphs. The retained implementation needs no graph cache or
  intermediate host polling. Larger individual scenes may favor that design;
  these tests do not establish its performance for thousands of bodies per scene.

Seven selected C++/Python tests cover the retained implementation, including
workspace reuse across 1/31/32/33/65-contact shapes and non-tile-aligned capacity.
The optimization report records the final sanitizer results. Production solver
tolerances and per-environment beta semantics are unchanged.

These resource and memory figures describe the measured 3D-only revision. The
shared private contact tile now reserves six rows for resident 4D/6D
simulation, so they are not current allocation estimates.

### Experimental resident simulation rollouts

[`CudaSimulator`](../include/stacking_core/simulation/cuda_simulator.hpp) implements
the four subsequent stages through the same optional `simulation-cuda` target:

1. Assemble effective dynamics and contacts from canonical `SceneSnapshot`s on
   device. This includes offset inertial frames, damping, gravity, dynamic,
   static and kinematic bodies, DSF–DSF and plane–DSF features.
2. Integrate frame-linear/body-angular velocity and normalized orientations.
   Stable geometry-pair slots match warm impulses, auxiliaries and beta across
   consecutive timesteps; disappearing contacts lose their warm state. Warm
   impulses and auxiliaries are stored as scene-frame wrenches and re-expressed
   in each step's contact rows, as the CPU solver's row basis does, so turning
   tangents or patch axes do not misplace them.
3. Run multiple phases while keeping evolving body/contact state on device.
   Each scene has independent step limits, monitored bodies, energy/quiet
   stopping, accumulated motion limits and optional trajectory samples.
4. Assemble curvature-based elliptical patches and solve 4D limit-surface
   contacts, including torsional friction and the CPU projection's degenerate
   and anisotropic branches. The elliptic integral uses an AGM evaluation.
5. Solve 6D limit-surface contacts: the 4D rows plus tipping moments about the
   patch principal axes, bounded so the center of pressure stays inside the
   patch. Axes come from a closed-form 2×2 eigenvector, and moment rows use the
   CPU's mass-to-inertia length scaling.

`run()` accepts independent problems with unique request IDs. Models are cached,
but every call starts cold branches from its explicit input snapshots. Ordinary
phase transitions reset warm contacts and metrics; velocities reset only with
`reset_motion`. Mobility overrides persist into subsequent phases.
`continue_previous` extends a phase with unchanged timestep, roles, monitored
bodies and energy threshold. The minimum-step criterion may change between
continued phases. `max_total_steps` optionally caps the cumulative step count
across them (zero disables the cap). It preserves warm contacts, elapsed
steps, quiet count and body motion integrals. This supports extending a short
validation phase without restarting its physics state. Continuation currently
applies within one `run()` call, not across separate calls.

Energy is `(m*|v|² + wᵀ I_body w)/m`; each body's motion integral accumulates
`sqrt(energy)*dt`. Result maxima are across monitored bodies at the final step,
not maxima over time. The result owns its final snapshot and requested samples,
shares immutable models, and includes phase metrics and final-step solver
statistics. Contact features describe the state immediately before the final
integration, matching CPU simulation. A finite iteration-limit/stagnated solve
is integrated as on CPU, with `unconverged_steps` reported explicitly.
Numerical, geometry and capacity failures return no final snapshot for that job.

An optional `phase.robustness = CudaRobustnessStopping()` provides the
applications' single-body noisy-placement stopping rule. Set its `min_time`
and `max_time`, and the phase's `energy_threshold`, `motion_limit`,
`quiet_steps`, and one explicit `monitored` body. It uses FP64 mass/inertia and
metric accumulation, the legacy extra `R.T @ angular` convention, and strict
`step * dt > time` comparisons. Physical simulation remains FP32. Near-limit
steps (`integral > 0.9 * motion_limit`) contribute to the stopping quiet count;
`settled_steps` counts only genuinely low-energy steps after the minimum time.
Motion-limit failure takes precedence when stop conditions coincide. This mode
cannot continue or be continued by another phase. Ordinary structural stopping
is unchanged.

Use `sample_stride = 0` to return only the stopped final snapshot and metrics;
robustness callers no longer need full-horizon sample histories. Nonzero strides
still include the early final step. Python sample-replay tests cover strict time
bounds, the near-limit shortcut, simultaneous motion/quiet conditions, and
anisotropic inertia under rotated poses. FP64 device arithmetic is tested within
floating-point tolerance; it is not a promise of bit-identical CPU arithmetic at
arbitrarily close threshold boundaries.

There is no per-timestep state download or CPU simulation retry. Simulation
steps replay in CUDA Graph groups of 32. Host code checks progress between
groups and stops submitting once every job has finished; a partial final group
uses direct launches. Device status guards retain exact per-job stopping,
including jobs that finish partway through a group. Metrics/samples download at
phase boundaries, and final state downloads once. Each graph lives for one
phase, so captured pointers, grids and sample strides cannot outlive that phase.

Simulation scratch and sample allocations are reused by one simulator under its
run mutex. Logical sizes reset on each call/phase and grow only when necessary;
returned snapshots and samples own their data. Buffers are released on the
owning CUDA device. Branch state still resets from explicit inputs on each call.
Contact compaction/incidence assembly currently uses one GPU thread per scene
in stable order; grouping launches does not change that work or solver math.

The initial geometry dispatch supports DSFs up to the existing 64-node limit
and planes; point geometry is rejected explicitly. Pair capacity bounds all
potential geometry pairs involving a body that is dynamic in any phase, before
per-step broad-phase filtering. Contact and incidence capacities bound active
constraints. Overflow rejects the whole scene and leaves neighboring jobs
independent; no contacts are silently dropped.

Python exposes `CudaSimulator`, `CudaSimulationProblem`, `CudaSimulationPhase`
and typed results. CUDA builds report `simulation_solve`,
`simulation_experimental`, `simulation_contacts_4d`, and
`simulation_contacts_6d` as true. For example,
with an existing `scene`:

```python
phase = stacking_core.CudaSimulationPhase()
phase.dt, phase.steps = 0.01, 400
problem = stacking_core.CudaSimulationProblem()
problem.scene, problem.phases = scene, [phase]
solver = stacking_core.CudaSimulator(stacking_core.CudaCapacity.small(32))
result = solver.run([problem])[0]
```

The [rollout report](../benchmarks/results/cuda-simulation-rollouts.json) measures
two six-node ellipsoid stones over a plane, 100 steps of 0.002 s, on the RTX
5060 Ti and twelve reused Ryzen 9 9900X workers. Medians follow one warmup and
three timed runs; GPU time includes host staging, allocations, transfers,
geometry, constraints, integration and result construction. Initial scene and
solver construction are excluded for both backends.

| Contact model | Scenes | GPU (ms) | 12 CPU workers (ms) |
| --- | ---: | ---: | ---: |
| 3D | 32 | 14.09 | 3.40 |
| 3D | 128 | 15.63 | 9.72 |
| 3D | 512 | 30.66 | 33.41 |
| 4D | 32 | 15.12 | 2.84 |
| 4D | 128 | 16.58 | 9.11 |
| 4D | 512 | 37.56 | 36.77 |

All jobs complete. Largest final CPU/GPU position difference is 2.37e-5 m;
linear/angular velocity differences are 7.53e-4 m/s and 2.11e-4 rad/s. Five of
51,200 timesteps in the 512-scene 3D run do not meet solver convergence criteria;
the other measured cases report zero. CPU statistics here describe final steps
only, so these counts are not a comparison of all CPU/GPU timestep convergence.
Small batches favor CPU; even at 512 scenes the 4D GPU run is slightly slower.
This synthetic workload does not establish excavator throughput or acceptance.

Eight selected CUDA-build tests and five CPU-only tests pass. Checks include
free motion with rotated offset inertia, plane/DSF and DSF/DSF contact, 4D
spinning stacks, CPU projection comparisons, phase continuation, early stops,
sampling, kinematic motion, reordered bodies, mixed contact dimensions and
capacity isolation. All four Compute Sanitizer modes pass. CUDA 13 / sm_120
ptxas reports zero spill loads/stores for the new scene kernels and both
constraint specializations. Registers range from 26 to 72; stack frames remain
in dynamics (176 bytes), assembly (24), integration (32), and the 4D solver (32).
Zero compiler-reported spills does not mean zero local-memory overhead.

The subsequent [22-stone simulation test](../benchmarks/results/cuda-simulation-recorded22.json)
uses the saved excavator checkpoint, current assets, and the structural profile
with all 22 stones dynamic over a static plane. It includes 56 DSF components
(12–48 nodes, sharpness 6–20), 1,543 potential geometry pairs, and 82 initial
contacts. A batch repeats this exact initial scene independently, without
application stopping or acceptance filters. It tests full-stack dynamics,
rather than a candidate settling against a frozen background.

This test caught an omitted local-geometry transform in the new simulator's
broad-phase bounds. Three initial contacts were lost, causing large trajectory
differences. Bounds now use `frame_from_body * body_from_geometry`, consistent
with CPU collision and the existing GPU posegen path. The corrected first-step
contact identities match CPU, and a regression covers offset DSF components
against planes and other DSFs. Eight selected tests and all four CUDA sanitizer
modes pass after the correction.

With 100 steps at 0.01 s, maximum final position differences are 0.293 mm (3D)
and 0.223 mm (4D). Final contact counts match: 75 and 74 respectively. GPU has
two unconverged steps per 3D scene and one per 4D scene at unchanged tolerances.
Both backends move some stones approximately 0.6 m from their initial poses;
the fixture's historical settled marker does not qualify stability under the
current profile and all-dynamic roles. Broader branch diversity and consumer
settling/structural-validation acceptance still need qualification. The
stacking-apps simulation backend has not been switched to CUDA.

For 512 scenes × 100 steps, measured GPU/12-worker CPU medians are 6.364/33.287 s
for 3D (5.23×) and 6.915/39.774 s for 4D (5.75×). These apply only to completed
one-second rollouts. The longer
[trajectory diagnostic](../benchmarks/results/cuda-simulation-recorded22-trace.json)
originally hit `geometry_failure` at step 139 for 3D and step 331 for 4D; CPU
completed 400 steps. No four-second GPU speedup claim follows from the
100-step benchmark.

The [isolated-query diagnosis](../benchmarks/results/cuda-simulation-geometry-diagnosis.json)
identifies both failures as finite DSF queries for separated components of
stones 40 and 47. Direction residuals plateau at 1.092e-6 and 1.115e-6 against
a 1e-6 tolerance, even with 1,000 diagnostic iterations. CPU confirms gaps of
0.277 m and 0.793 m, far beyond the 0.01 m contact margin. CPU/GPU gap errors
are below 7e-8 m. The simulator now filters finite nonconverged queries whose
projected support separation exceeds the contact margin plus an FP32 rounding
allowance. The allowance accounts for witness coordinates, body/local
translations and geometry bounds. Possible contacts retain strict convergence
checks; query tolerance, precision and iteration limits are unchanged.

The [post-fix validation](../benchmarks/results/cuda-simulation-separation.json)
completes both 400-step rollouts. All step-100 error metrics remain identical,
and GPU poses exactly match the pre-fix trajectory through its last successful
steps (138 / 330). Long-horizon agreement remains unqualified: maximum position
errors at step 400 are 0.318 m (3D) and 1.457 m (4D). The 4D error is already
0.567 m at step 330, before the first separation bypass. This fixes false
geometry failures without resolving the existing trajectory divergence.

Failed rollouts now optionally return `geometry_failure` diagnostics: the pair,
zero-based phase, one-based attempted step within the phase, query status,
termination, iterations, residuals, and a snapshot entering the failed step.
The normal successful-result snapshot remains absent on failure. Exact FP32
poses for the pair are also retained because canonical snapshot normalization
can alter low bits and change query termination. The isolated query fixtures
retain reproducibility of the original search plateaus after the simulator's
separation check is applied.

[Simulation acceleration](../benchmarks/README.md#cuda-simulation-acceleration)
now specializes DSF queries to geometry-only results, compacts active queries,
cooperatively gathers SubADMM momentum residuals, and assembles contact graphs
in parallel with stable contact/incidence order. The query result shrinks from
588 to 64 bytes, and the specialized kernel uses 113 registers versus 139.
Recorded22 batch-512 times for 100 steps fall from 6.345 to 4.784 s (3D) and
6.879 to 5.308 s (4D), comparing a baseline warm call with three final warm
calls' median. Captured GPU states and solver statistics remain identical
through the sequential experiments. These measurements repeat one scene per
batch; heterogeneous MCTS throughput and CPU/GPU long-horizon agreement remain
separate qualification tasks.

#### 6D patch contacts

The shared contact tile grows from four to six rows (276 to 412 bytes per
contact), and warm slots from 52 to 76 bytes per potential pair. Rows are
separate arrays, so 3D and 4D solves read no additional memory. Constant
tangent-column indices removed the assembly kernel's 24-byte local frame. All
four Compute Sanitizer modes pass on the scene simulation tests.

Per-phase `clock64()` timing of the solve (Nsight Compute counters were not
available) showed the contact projection phase dominating the 6D iteration,
mostly through serialized loads rather than arithmetic. Four changes, applied
to every contact dimension, followed:

1. The moment-ellipse projection solves `F(kappa)^(-1/2) = 1` by Newton from a
   lower bound that is within about sqrt(2) of the root, and stops on a step
   relative to `kappa + min(limit^2)`. Against an exact reference over 200,000
   random ellipses (axis ratio to 1e-3), the worst error falls from 4.1e-4 to
   1.0e-5 of the semi-axis, and iterations from 6.2 to 1.7 on average. The CPU
   projection uses the same algorithm.
2. Job and contact fields are read into registers once per iteration and
   contact; float tile stores could otherwise alias them and force reloads.
3. Failure flags are combined per contact, so a conditional atomic inside a
   row loop no longer prevents the next row's loads from being issued early.
4. The solve uses 128-thread blocks bounded to eight per SM (64 registers).
   `solve<4>` and `solve<6>` have no spills; `solve<3>` spills 24 bytes.

Changes 2–4 keep every GPU fingerprint. 6D fingerprints are compared with
`--fmad=false`, because nvcc may choose a different valid FMA contraction in
the inlined 6D projection when unrelated code changes.

Batch 512, 100 steps, warm medians of three calls:

| Scene | Model | Before | After |
| --- | --- | ---: | ---: |
| recorded22 | 4D | 4.67 s | 4.27 s |
| recorded22 | 6D | 4.62 s | 3.89 s |
| two-stone rollout | 4D | 56 ms | 33 ms |
| two-stone rollout | 6D | 70 ms | 44 ms |

On recorded22, `solve<6>` falls from 2.38 to 1.61 s and is now level with the
DSF contact queries. Against the revision before 6D, 3D and 4D final states
moved by at most 0.13 mm after 100 steps.

#### Query separation certificate

Bounding boxes with the contact margin admit many DSF–DSF pairs that the full
query then finds beyond the margin: 320 of 383 per recorded22 step. Each
pair slot keeps the normal of its last full query. Separation of the two
supports along any unit direction bounds the distance from below, so before
queueing a pair, `features` evaluates both supports along that normal and
skips the query when the separation exceeds the margin plus the FP32 guard of
`support_separated`. Skipped pairs would have been discarded after the query,
so every GPU fingerprint is unchanged. Result slots are cleared when a run
starts.

At batch 512, recorded22 falls from 4.27 to 3.25 s (4D) and from 3.89 to
2.88 s (6D). The contact query kernel drops from 1.55 to 0.36 s, and the
certificate adds 0.25 s to feature selection. The solve is again the largest
cost, at 57% of GPU time for 6D.

Enabling the existing direction warm start for the remaining queries saved
only 2–3% and was not kept: its test of the previous result's gap lets a pair
that has just begun to penetrate start from its old normal, and penetrating
DSF pairs can converge to a different optimum than the center-line start.

## Implemented CUDA infrastructure (Step 2)

`STACKING_CORE_ENABLE_CUDA` defaults to `OFF`. Enabling it adds the exported
`stacking-core::cuda` and `stacking-core::posegen-cuda` targets; the CPU targets
and convenience target acquire no CUDA dependency. The CUDA build requires
CMake 3.24 or newer. The default architecture is the local GPU (`native`);
set an explicit architecture for a redistributable build. The local RTX 5060 Ti
was checked with CUDA 13.0 and architecture 120:

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DSTACKING_CORE_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DSTACKING_CORE_BUILD_PYTHON=ON -DPython_EXECUTABLE="$(command -v python)"
cmake --build build-cuda --target stacking-core-python stacking-core-cuda-test stacking-core-cuda-geometry-test -j 6
ctest --test-dir build-cuda -R 'cuda|posegen-workload|stacking-core-python-test' --output-on-failure
```

The public interfaces are [CudaContext/CudaWorkspace](../include/stacking_core/cuda/context.hpp)
and [posegen batch preparation](../include/stacking_core/posegen/cuda.hpp).
The context owns a CUDA device, a stream, and an immutable model cache keyed by
model object identity. Identical numeric IDs do not merge different models.
Packing preserves canonical, already-centered DSF nodes and local transforms,
materials, bounds, inertials, scene frames, entity IDs, poses, motion, mobility,
and solver role tags. DSF coordinates use FP32 structure-of-arrays
storage, with 32/64-node buckets and explicit active counts. Larger DSFs produce
an unsupported-input status without truncation. Points and planes retain their
geometry tags; packing them does not imply implemented GPU collision support.

A workspace allocates padded body/geometry arrays and base pair/contact/incidence
topology storage once. `upload_posegen_batch` validates CPU posegen inputs,
rejects non-ADMM methods explicitly, and uploads scenes and role tags. It does
not solve, upload solver configurations, assemble contacts, or cache backgrounds.
Those numerical data and algorithms belong to later steps. Upload/download are
synchronous in this first version. Calls sharing a context are serialized;
workspaces retain their context and source snapshots, and allocations are freed
on their owning device even after the public context wrapper is destroyed.

Every upload resets unused slots and topology counters. Body/geometry capacity
errors and unsupported DSF sizes are per-job statuses; failed jobs have no active
bodies or geometries. Batch-size overflow and malformed inputs throw before
replacing the prior batch. The device append helper checks capacity atomically
before returning a writable slot, invalidates the whole job on overflow, and
never grows the count past capacity. An overflow's `required` field is a lower
bound, not necessarily the final number that a larger solve would generate.
No automatic retry or numerical fallback is implemented yet; the caller chooses
a larger workspace or CPU execution.

Python always exposes `cuda_capabilities()`, including build availability,
devices, and runtime errors. Step 2 reported both solver capabilities as false;
Step 5 exposes experimental posegen; Step 7 now also exposes experimental
`simulation_solve` and `simulation_contacts_4d`.
CUDA builds additionally expose preparation types:

```python
info = stacking_core.cuda_capabilities()
context = stacking_core.CudaContext(0)
workspace = context.create_workspace(stacking_core.CudaCapacity.small(batch=32))
item = stacking_core.CudaPosegenBatchItem(7, problem, config)
statuses = workspace.upload_posegen([item])  # prepares data only
assert statuses[0].status == stacking_core.CudaStatus.ready
```

Validation covers 32/64-node packing and padding, transformed compound geometry,
model-ID collisions, Small/Medium workspaces, reordered views, mixed overflow
jobs, unsupported node counts, slot reuse, ownership, and concurrent device
pair/contact/incidence overflow. The [retained 22-stone packing test](../benchmarks/test_cuda_packing.py)
uploads all 256 native stage inputs without stacking-apps or the deleted `.stack`
file. CPU-only and CUDA-enabled Python checks pass, and both installed packages
link from standalone C++-only consumers; CPU-only package discovery does not
require CUDAToolkit. Compute Sanitizer memcheck, racecheck, and initcheck report
no errors for the CUDA workspace tests on the local GPU. These are preparation
and resource-safety checks, not solver parity tests or speedup measurements.

## Implemented GPU geometry queries (Step 3)

[CudaWorkspace::evaluate](../include/stacking_core/cuda/context.hpp) accepts
batched [typed queries](../include/stacking_core/cuda/queries.hpp) for DSF
geometry support, compound body support, DSF–DSF contacts, target Hausdorff
features, ground support, and box-face penetration. Each query uses one full
warp, with active nodes distributed over 32/64-node buckets. All numerical
arithmetic and storage use FP32; no fast-math compilation is enabled. Maximum
projection normalization and the model's coefficient cutoff match the CPU
support equations. Local geometry offsets, world translation derivatives, and
right body rotation derivatives are preserved. CPU canonical models remain in
double precision; packing converts them to FP32 and rejects out-of-range values.

The layout follows the [cuDSF warp collision kernel](../../../learn_cuda/cuDSF_legacy/src/implementations/device/dsf32_collision_detection_warp.cu):
DSF–DSF contact warps load one or two nodes per lane once and retain them across
direction iterations. Lane 0 performs the small trust-region update and
broadcasts the direction and stopping decision. Compound supports still visit
components sequentially, loading the component's nodes as needed. Integer powers
use repeated squaring, as in cuDSF's math helpers. Stacking-core's normalized
support equations and tangent curvature are preserved.

Support/ground/box, contact, and Hausdorff have separate kernels. The existing
mixed-query API preserves result order and launches only the kinds present in
the batch. Each kernel skips other kinds at whole-warp granularity. There is no
full per-thread result object: lanes initialize and write the global output
cooperatively. Lanes 0–11 each own one Jacobian column. Lane 0 factors the 3×3
system, broadcasts scalar LU rows/pivots, and each participating lane solves its
own right-hand side. No lane holds a full 3×12 matrix.

For FP32 stability, support curvature is accumulated as an equivalent weighted
covariance instead of subtracting large outer products. The support value uses
the normalized power sum directly. Near stationarity, when predicted and actual
objective changes are both within an FP32 rounding allowance, a decreasing
tangent residual resolves the trust-region acceptance tie. Default direction
tolerance remains 1e-6; roundoff does not silently enlarge it.

Contact and Hausdorff queries return witnesses, normals, signed gaps, selected
component indices, and full 12-column pose Jacobians (first body, then second).
For Hausdorff, the first body is the target and the second is the candidate.
Target DSFs are alternative containing regions. The signed margin is
`max_i min_{|u|=1}(h_target_i(u) - max_j h_candidate_j(u))`: each direction
solve fixes one target DSF and retains compound support for the candidate.
The largest component margin supplies the witnesses and derivatives, with
first-component tie breaking. This allows a stone inside either arm of an
L-shaped target while penalizing placement in its concave gap. It requires the
whole candidate convex hull to fit inside one target component; it does not
implement containment across the full union of several components. Separate
target bodies still contribute separate penalties to the pose objective.

CPU and CUDA both run a direction solve per target component. CUDA selects the
largest margin with derivative-free query outputs and then solves that component
with derivatives; single-component targets retain one solve. Direction searches
remain local, and active target/candidate component switches can be nonsmooth.
The formula describes the intended optimized margin, not a guarantee of a global
minimum from the numerical direction solver. Tests in
`test/posegen/hausdorff_test.cpp` and `test/cuda/geometry_test.cpp` cover both L
arms, the concave gap, component reordering, and active-feature derivatives.
The implicit 3×3 derivative system uses a pivoted solve, a scale-relative pivot
guard, and a backward-error check. It does not form an explicit inverse.
Support, ground, and box queries use the first six pose columns. Ground is one
geometry against a horizontal height; box is compound support against the
oriented face `dot(direction, point) = bound`, with positive penetration clamped
at zero. The pose objective's weights and penalties belong to Step 5.

Execution status and direction termination are separate. A `success` status
means finite query/derivative evaluation; inspect `termination` and `residual`
before using an optimized feature's derivatives. `iteration_limit` or `stalled`
can accompany CPU agreement without establishing a stationary solution.
`ill_conditioned` marks a rejected implicit solve or an unresolved near-zero
gap; its derivative fields must not be consumed. For DSF contacts, witness
separation at or below `8 * FLT_EPSILON * max(norm(point_first), norm(point_second))`
is unresolved for the signed-distance derivative. Geometric witnesses, normal,
gap and convergence diagnostics remain available. A future posegen integration
must handle this status explicitly; there is no automatic CPU retry. Pivot and residual checks do not guarantee forward accuracy
for every geometry. Compound feature transitions also make finite-difference
comparisons inappropriate when the selected component changes.

`detect_pairs` performs transformed body and geometry AABB tests with an explicit
margin and deterministic compaction. FP32 bounds round outward and include a
transform-rounding allowance, so extra boundary pairs can be retained. It preserves SceneView order and local
geometry identity. The caller can exclude target tags and select candidate
pairs with the candidate second. Pair indices refer to the per-job geometry
instance array; `download()` supplies the mapping to bodies and local geometries.
An overflow invalidates that job and returns no partial pair set; re-upload
before retrying. Included plane/point collision geometry is explicitly
unsupported. Compound support follows CPU posegen by selecting among DSFs.

Query buffers allocate lazily, reuse their high-water capacity, and count toward
`allocated_bytes`. Queries per job are bounded by the workspace's pair capacity.
This first API synchronously uploads queries and downloads results; numerical
kernels execute on the GPU. Device-resident contact graph assembly and objective
integration belong to Step 5 below. Python exposes these APIs when
`cuda_capabilities()['geometry_queries']` is true. CUDA builds report
`geometry_precision='float32'`, and Python result arrays have dtype `float32`.

```python
query = stacking_core.CudaQuery()
query.kind = stacking_core.CudaQueryKind.contact
query.job, query.first, query.second = 0, 0, 1
query.geometry_first = query.geometry_second = 0
result = workspace.evaluate([query])[0]  # after upload_posegen(...)
assert result.status == stacking_core.CudaQueryStatus.success
# Check result.termination before using optimized-feature derivatives.
```

Initial numerical comparisons are deliberately restricted to **sharpness < 25**.
Synthetic support tests use 2, 10, 20, and 24, 6–64 nodes, scales from 1e-4 to
1e4, rotated frames, local offsets, and zero-node supports. Contact tests cover
penetration, separation, reversed pairs, and independent finite differences of
gap, witness, and normal derivatives. Target, support, ground, and box derivatives
also have finite-difference checks. Overflow, inactive slots, unsupported
geometry, role ordering, and query-buffer reuse are exercised.

The [retained-workload test](../benchmarks/test_cuda_geometry.py) compares 24
scenes (one per worker from tabletop-placed3 and excavator-recorded22), including
746 tabletop and 5,622 excavator contact pairs, against CPU supports, collision
pairs, gaps, and full Jacobians where resolvable. All 6,368 feature comparisons
pass; 5,816 contacts also pass derivative comparisons. The remaining 552
excavator contacts are explicitly flagged near-zero-gap cases. Tests independently
check their CPU gaps are below an FP32-scale resolution bound and do not count
them as derivative agreement. It caps sharpness at 24 in an in-memory test
copy only; the frozen corpus, original CPU baseline, and runtime models remain
unchanged. These are geometry comparisons on modified-sharpness fixtures, not
replays of the original full solver's outputs.

Declared FP32 comparison tolerances are `tol * (1 + abs(reference))`: support
height 2e-5, contact gap/witnesses/normal 5e-5, contact Jacobians 2e-3, and target
Hausdorff values/Jacobians 2e-5. Support vectors and matrices use reference-norm
scaling with tolerance 2e-5 to cover the tested geometry scales. Central finite
differences use a 2e-3 step, with tolerances of 5e-4 for support/ground/box,
2e-3 for contact gap, 5e-3 for contact witnesses, 1e-3 for contact normal, and
2e-3 for a smooth, converged Hausdorff feature. A nonconverged compound Hausdorff
case is checked for CPU parity separately. Higher sharpness has not been accepted
for numerical parity. No sharpness clamp or CPU retry is silently applied at runtime.

On the local RTX 5060 Ti, all eight selected CUDA/Python/posegen tests and all
three selected CPU-only regressions pass. Compute Sanitizer memcheck,
racecheck, initcheck, and synccheck report no errors for the FP32 geometry test.
Installed query APIs also pass standalone C++-only linking and Python import/
execution checks.

### FP32 resources and measured query throughput

Final CUDA 13.0 `-O3`, `sm_120` compiler reports show zero stack allocation and
zero spill loads/stores in every geometry kernel:

| Kernel | Registers/thread | Theoretical occupancy at 128 threads/block |
| --- | ---: | ---: |
| Support/ground/box | 90 | 41.67% |
| DSF–DSF contact | 96 | 41.67% |
| Hausdorff | 127 | 33.33% |
| Pair detection | 66 | 58.33% |

The previous combined FP64 query kernel used 255 registers, a 2,912-byte stack,
and had 16.67% theoretical occupancy. These are compiler/CUDA occupancy API
measurements, not proof of full GPU utilization. Runtime performance counters
remain unavailable because Nsight Compute returns `ERR_NVGPUCTRPERM`.

The [query benchmark](../benchmarks/cuda_queries.cpp) uses 32-node, sharpness-20,
two-body contacts and reports warmed host-to-host batch latency including query
upload and result download. It excludes scene upload and initial allocation.
Five alternating runs of each version, with five warmups and 30 timed calls per
batch, produced these median latencies:

| Queries/batch | Previous FP64 | Revised FP32 | Ratio |
| --- | ---: | ---: | ---: |
| 32 | 0.7234 ms | 0.04164 ms | 17.4× |
| 128 | 0.7176 ms | 0.04914 ms | 14.6× |
| 512 | 2.5970 ms | 0.08207 ms | 31.6× |

Both versions converged on every benchmark query in five direction iterations;
maximum tangent residuals were about 3.2e-10 (FP64) and 4.7e-7 (FP32). This
measures the combined precision/layout/numerical rewrite against the initial
prototype, not an isolated FP32 effect, and not full posegen or MCTS speedup.
Raw runs, compiler reports, source hashes, and limits are retained in
[cuda-geometry-fp32.json](../benchmarks/results/cuda-geometry-fp32.json).
Build/run with `cmake --build build-cuda --target stacking-core-cuda-query-benchmark`
and `build-cuda/test/cuda/stacking-core-cuda-query-benchmark`.

Query-type dispatch is uniform within each warp. Node masking, lane-0 updates,
and column ownership intentionally leave subsets of lanes active. Full-mask
support reductions and broadcasts are reached by every lane in an active warp.
No zero-divergence or full-utilization claim follows from the spill-free report.

## Implemented GPU force graphs (Step 4)

[`CudaForceSolver`](../include/stacking_core/posegen/cuda_force.hpp), exported by
`stacking-core::posegen-cuda`, solves batches of **frozen CPU contact graphs** in
FP32. The public C++ and Python inputs contain nodes, ground/pair incidences,
3×6 contact Jacobians, gap/friction, candidate index, and the existing posegen
configuration. This API does not build contacts or switch `PoseGenerator` to
GPU. Full objective/outer-loop integration is provided by the experimental
Step 5 API below. Python reports `force_graph_solve=True`.

The [implementation](../src/posegen/cuda/force.cu) follows the CPU graph ADMM
update order with four separate kernels per sweep:

1. One thread per contact computes the previous-force representative, incidence
   RHS, and diagonal penalty.
2. One warp per body gathers its incidence coordinates, assembles the 6×6
   capacitance matrix, applies partial-pivot LU, and updates its force copies.
   Factors persist until that job changes beta. The tiny matrix scratch uses
   768 bytes of shared memory per 128-thread block.
3. One thread per contact projects the expanded four-component cone variable
   and updates the unscaled cone/consensus duals.
4. One warp per job reduces CPU-defined residuals/scales, updates both betas at
   the configured interval, and freezes converged or failed jobs.

Consecutive kernels run on one owned stream, providing phase boundaries.
Incidences are grouped by body; contacts reference those slots. The iteration
loop remains on the host and checks for remaining active jobs every 32 sweeps.
There is no CPU body solve, device allocation, or force-state download inside
an ADMM iteration. Kernel fusion and CUDA graph capture are still future work.

The implementation retains mass normalization, boundary wrench suppression,
pair-copy regularization, candidate-only complementarity, and the CPU's
previous-force representative convention. The returned force-value terms
match `PoseObjective`, including its omission of wrench constants for isolated
nodes. Final wrench vectors, cone violation, and envelope contact multipliers
are also returned. When both force weights are off, forces and duals reset to
zero with zero ADMM sweeps; the smoothed cone is intentionally not enforced in
this CPU-compatible path.

Warm starts are explicit per-contact force copies, representatives, auxiliaries,
and **unscaled** duals. The caller must match topology/order and contact frames;
a stale vector length is rejected. Each call restarts beta from its supplied
configuration, just as CPU `ForceGraph::solve` does. Changed graphs/configuration
are repacked, so factors cannot leak across calls or reused job slots.

Buffers are allocated once from `CudaCapacity.batch/bodies/contacts/incidences`.
Per-job body/contact/incidence overflow returns the existing capacity diagnostic
and no partial force state. Malformed graphs/configuration throw before upload.
Nonfinite arithmetic or singular body factors return `numerical_failure` with
no force state; reaching the iteration cap returns `iteration_limit`, never
success. This backend accepts only `graph_admm` and does not silently substitute
another force solver.

A minimal Python frozen-graph solve:

```python
import numpy as np
import stacking_core as core

solver = core.CudaForceSolver(core.CudaCapacity.small(batch=512))
problem = core.CudaForceProblem()
problem.candidate = 0
problem.nodes = [core.CudaForceNode()]
contact = core.CudaForceContact()  # second=UINT32_MAX means ground
contact.jac = [np.hstack((np.eye(3), np.zeros((3, 3)))), np.zeros((3, 6))]
problem.contacts = [contact]
result = solver.solve([problem])[0]
assert result.status == core.CudaForceStatus.converged
problem.warm_start = result.state
```

### Step 4 validation

The [native tests](../test/cuda/force_test.cpp) compare the existing double-precision
`ForceGraph` against GPU forces, auxiliaries, unscaled duals, cone multipliers,
objective terms, net wrenches, and residuals. Fixed iteration prefixes 1, 2, 19,
20, 21, 40, and 41 check beta-update boundaries and factorization counts. Cases
include off-diagonal wrench weights, boundaries, mass ratios, isolated bodies,
empty graphs, disabled force objectives, warm starts, iteration caps, numerical
failure, changed coefficients/topology, reordered batches, slot reuse, and each
force capacity limit. Independent reconstruction checks the force value and
wrenches and bounds physical cone violation by the reported primal residual.

The [retained-workload test](../benchmarks/test_cuda_force.py) builds CPU contact
graphs at all 256 saved stage inputs of each workload, then freezes those graphs
for independent CPU/GPU force solves. Only the in-memory DSF sharpness is capped
at 24; saved poses, force configuration, and source fixtures are unchanged.
These are cold force solves at saved input poses, not full posegen replay or
reproduction of the original solver's warm history.

| Frozen inputs | Graphs | Contacts across graphs | Converged | Iteration-limited | Maximum scaled force error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tabletop placed-three | 256 | 9,777 | 147 | 109 | 8.35e-4 |
| Excavator recorded-22 | 256 | 15,512 | 256 | 0 | 2.07e-4 |

CPU and GPU convergence classifications agree for every graph. Iteration counts
can differ: 58 tabletop graphs differ by at most three iterations, and 107
excavator graphs by at most four. Scaled force error is
`abs(gpu-cpu)/(1+abs(cpu))` per representative-force coordinate. Declared
workload tolerances are 1e-3 for forces/auxiliaries, 3e-4 for objective terms and
wrenches, 5e-4 for residuals, and 1e-3 for cone multipliers. Synthetic force-state
checks use 3e-4; fixed-prefix beta checks use 1e-3 and exact update/factor counts.
Independent value/wrench reconstruction uses 5e-5. The force iteration limits
and convergence tolerances are not relaxed to obtain these comparisons.

On the RTX 5060 Ti, CUDA 13.0, `sm_120`, Release `-O3` without fast math, all
seven force kernels compile with zero stack/spill bytes and 34–40 registers per
thread. The body kernel uses 40 registers and 768 bytes shared memory per block.
This is compiler resource evidence, not measured runtime utilization.
Compute Sanitizer memcheck, racecheck, initcheck, and synccheck pass. Ten selected
CUDA-build regressions and three CPU-only regressions pass. An installed
C++-only consumer links `stacking-core::posegen-cuda` and solves 512 jobs.

The force workspace with Small capacity at batch 512 reserves **106,747,904
bytes (101.8 MiB)**, excluding scene/model/query buffers and CUDA runtime overhead.
Its capacities are per job: 32 bodies, 512 contacts, and 1,024 incidences. This
is much larger than the Step 3 benchmark's 512 individual contact queries,
which are not 512 complete force graphs. Smaller explicit capacities reduce
this reservation. Test wall times include graph packing, transfers, and solve;
CPU test times additionally include reference construction and assertions and
are not published as a speedup benchmark.

## Experimental batched GPU posegen (Step 5)

[`CudaPoseGenerator`](../include/stacking_core/posegen/cuda_pose_generator.hpp)
now runs the complete numerical posegen loop in FP32. It is an explicit,
experimental backend in `stacking-core::posegen-cuda`; `PoseGenerator` remains
the CPU solver. CUDA Python builds report `posegen_solve=True` and
`posegen_experimental=True`. This advertises API availability, not completion
of the consumer acceptance gate. Simulation remains unavailable on CUDA.

```python
solver = stacking_core.CudaPoseGenerator(stacking_core.CudaCapacity.small(32))
items = [stacking_core.CudaPosegenBatchItem(request_id, problem, config)]
results = solver.solve(items)
for out in results:
    if (out.status == stacking_core.CudaPosegenStatus.converged
            and out.result.solver.force_solver.converged):
        pose = out.result.optimal_pose
```

Each item optimizes one candidate's six pose coordinates against its scene,
targets and boundaries. Items carry independent configurations and request IDs.
The backend supports DSF-Vert bodies, analytic ground/box constraints and graph
ADMM. Other force methods are rejected; scenes containing other geometry types
return `unsupported_input`. Existing checked model/body/geometry/pair/contact/
incidence capacities apply. No contacts are truncated and no CPU fallback is
silently invoked.

The [host workspace](../src/posegen/cuda/pose_generator.cpp) uploads models and
scenes, then launches these device phases:

1. Generate candidate/background queries and cache invariant background
   features. DSF support, narrow phase and target Hausdorff queries use the
   existing warp-cooperative geometry kernels.
2. Build connected components, the reachable contact graph and body incidence
   lists. Geometry-aware witness matching transfers force/dual warm state from
   the last evaluated graph, including rejected-trial scratch.
3. Run the Step 4 graph ADMM kernels unchanged and compute objective values,
   six-dimensional gradients and approximate Hessians on the GPU.
4. Compute truncated-CG trust-region steps, pose updates, acceptance and
   transported BFGS updates. Accepted poses, objective data, forces, contact
   outputs and wrenches are stored separately from trial scratch.

Numerical intermediates stay on the device. The host reads a four-byte progress
flag between groups of up to 32 force sweeps and between outer iterations;
final result arrays are downloaded after the batch completes. Background
features are cached within a solve, but this first version rebuilds the force
graph each evaluation. Graph construction uses one cooperative 128-thread block
per job; contact contributions use one warp per contact and outer updates one
warp per job. Active geometry work is queued by query kind, without clearing or
launching warps for every padded query slot. See the scheduling measurements below.
Workspaces/models are reusable, while each `solve()` starts new request state.
There is no implicit warm history across calls. Step 6 now captures groups of
32 force sweeps in a CUDA Graph; the host still checks progress between groups.

A failed initial evaluation returns no numerical result. A later failure
returns the **last accepted** result with a failure status. Unresolved trial
geometry is rejected with a smaller trust region; an unresolved initial state
or exhausted geometry retries remains `geometry_failure`. `failed_query` and
`failed_feature` identify terminal geometry failures, and `geometry_rejections`
counts these trial rejections. `precision_limit` means a proposed pose change
rounds back to the same FP32 pose before satisfying the configured stopping
criteria. Other statuses distinguish iteration limits, numerical failure,
capacity overflow and unsupported input. Outer convergence does not imply
inner force convergence; both diagnostics must be inspected.

Geometry direction searches now evaluate translated coordinates to reduce
cancellation and stop on an unrepresentable direction update instead of an
absolute step-size cutoff. The direction tolerance remains 1e-6; the existing
near-zero-gap derivative guard still accounts for the precision of the uploaded
world coordinates. A separating support plane can discard a pair beyond the
activation margin without requiring its direction search to converge. These
changes also apply to the standalone geometry API and pass its regressions.

### Step 5 validation and remaining acceptance work

The native regression covers initial objective/gradient/Hessian agreement for
ground, pairs, compound geometry, boundaries and targets; a full CPU/GPU pose
trajectory; smooth finite differences; mixed/reordered batches and reused
slots; inner/outer iteration limits; unsupported geometry; precision limits;
unresolved geometry; and overflow both initially and after a valid accepted
state. Synthetic scalar comparisons use `abs(error)/(1+abs(reference))`, with
5e-4 for values/components and 2e-3 for gradients/wrenches. Hessians use relative
matrix norm with a 3e-3 tolerance. The BFGS transport convention is preserved.
`k_xy` contributes value, gradient and Hessian on both CPU and GPU; it was
previously value-only on both.

[`cuda_posegen.py`](../benchmarks/cuda_posegen.py) also evaluates all 512 retained
native stage inputs with sharpness capped at 24 in memory. The immutable corpus
and original high-sharpness CPU recordings are unchanged. Fresh CPU references
are computed with the capped models. The [recorded diagnostic report](../benchmarks/results/cuda-posegen-fp32.json)
is deliberately **not a passing full-posegen parity claim**:

| Workload | Initial evaluations within tolerances | Outer converged | Iteration limit | Precision limit | Geometry failure |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tabletop, 256 inputs | 254 | 223 | 32 | 0 | 1 |
| Excavator, 256 inputs | 255 | 204 | 14 | 36 | 2 |

The initial outliers include a near-contact unresolved derivative, a target
feature discrepancy, and a contact at the 0.1 activation cutoff whose inclusion
changes after FP32 rounding. Full trajectories are more sensitive: median
translation differences are about 6.6e-5 m (tabletop) and 9.7e-6 m (excavator),
but the 95th percentiles are about 0.023 m and 0.033 m. Large outliers and
nonconvergence remain visible in the report. Saved continuation tolerances
reach 1e-8; this implementation does not silently loosen them.

The diagnostic runs replay **independent frozen inputs from all four stages**.
They do not propagate new GPU poses and gap feedback through the actual
four-stage consumer schedule, include CPU retries, or demonstrate matching
apps acceptance. The Step 6 adapter now propagates the actual schedule and
has an explicit retry/precision-limit policy. Its measured outcomes and remaining
CPU-parity/performance gaps are recorded in [Step 6 validation](gpu-step6.md).
Contact/target feature transitions and release qualification remain open.

The Small workspace reserves 1,523,982,340 bytes for 256 jobs, or approximately
2.84 GiB for 512 jobs, excluding the model cache and CUDA runtime. This is
**512 complete posegen jobs**, each reserving up to 4,096 pair candidates and
512 contacts, not 512 individual contact queries. Padded feature buffers
dominated this original reservation. The scheduling optimization below compacts
execution descriptors while retaining padded feature storage. Timings in the report include first scene/model
upload, solve and result download but exclude constructor allocation. They are
single diagnostic runs, not consumer/MCTS speedup measurements.

Final validation passes 12 relevant CUDA/posegen/Python tests, three CPU-only
regressions and a plain C++ consumer of the installed package. Compute Sanitizer
memcheck, racecheck, initcheck and synccheck report no errors on the native
posegen regression suite. The RTX 5060 Ti / CUDA 13.0.88 / `sm_120` Release
compiler audit of the initial Step 5 implementation reports (updated scheduling
kernel resources are listed below):

| New posegen kernel | Registers/thread | Stack bytes/thread | Shared bytes/block |
| --- | ---: | ---: | ---: |
| Query generation | 64 | 0 | 0 |
| Graph assembly | 56 | 0 | 0 |
| Contact objective | 48 | 0 | 576 |
| Objective reduction | 40 | 0 | 0 |
| Trust-region step | 35 | 32 | 0 |
| Trial acceptance | 40 | 64 | 528 |
| Progress flags | 10 | 0 | 0 |

All report zero register spill loads/stores. The small outer-kernel stack
frames are still local storage and are not an occupancy/performance guarantee.
The revised shared geometry kernels use 90 registers for support, 139 for
contact and 148 for Hausdorff, with zero stack/spill bytes. Step 4 force kernels,
including force reconstruction, are unchanged. Subsequent scheduling profiling
is recorded below; force-reconstruction tuning remains deferred.

### Scheduling optimization: active queries and cooperative graph assembly

The changes were validated sequentially against the original Step 5 binary
(`f55e26b`). Neither solver tolerances nor numerical force/pose algorithms were
changed. The comparison uses both retained 256-item workloads, DSF sharpness
capped **in memory** at 24, the original Small capacities (including 4,096 pairs
per job), and five warmed repetitions per stage on the RTX 5060 Ti. Construction,
model preparation, and result comparison are outside the timed interval;
`solve()` uploads, execution, synchronization, and result downloads are inside.

| 256 independent stage solves | Original | Query queues | Plus cooperative graph | Total time reduction |
| --- | ---: | ---: | ---: | ---: |
| Tabletop three-body scene | 1.657 s | 1.338 s | 1.267 s | 23.5% |
| Excavator recorded 22 stones | 1.327 s | 1.012 s | 0.844 s | 36.4% |

These are GPU-to-GPU scheduling measurements, not CPU or end-to-end MCTS
speedups. The [measurement record](../benchmarks/results/cuda-posegen-scheduling.json)
retains all timing samples, binary identities, and hashes of the compared
outputs. The [comparison harness](../benchmarks/cuda_posegen_regression.py)
saves full outputs and fails if any exposed result field changes or repeated
solves are nondeterministic. At both stages, all 512 results match the baseline
exactly: statuses, failure diagnostics, accepted poses, objectives, gradients,
Hessians, contact outputs, net wrenches, constraint residuals, and solver stats.
This preserves the existing FP32 baseline; the CPU-parity limitations above
remain open.

The table uses a confirmation run of all three preserved binaries through the
same permanent harness. The report also retains the initial sequential runs,
which showed 22.4%/35.2% overall time reductions. One warmed excavator Nsight
Systems capture attributes graph assembly to 232.27 ms before and 37.46 ms
after; support/contact/Hausdorff kernels together fall from 413.61 ms to
77.22 ms. Force sweep counts remain unchanged. These are summed kernel times,
not additional wall-time savings to add to the table. The 256-job workspace
reservation increases from 1,523,982,340 to 1,524,509,700 bytes (about 515 KiB),
excluding immutable model allocations and CUDA runtime overhead.

**Query queues.** Query generation directly appends local result-slot indices
to three per-scene queues: support, contact, and Hausdorff. Only three counts
are reset per scene. Queue capacities are G+5, P, and B; the original check
already bounds background plus candidate pairs by P. The queue indices share
a padded allocation, while the potentially large feature buffers retain their
original addresses for background caching and failure reporting. Four support
warps, sixteen contact warps, and four Hausdorff warps per scene drain these
queues. Each warp still evaluates one query at a time using the same geometry
math. Counts stay on the device; there is no extra host synchronization, global
prefix scan, or cross-scene work-stealing mechanism. Large individual queues
therefore still have a load-balancing limit. The standalone query API keeps its
original launch path.

**Graph assembly.** One 128-thread block per scene snapshots the previous
force state, initializes bodies, constructs contact frames and Jacobians, and
copies warm state in parallel. Contact selection, connectivity, and incidence
slot reservation remain ordered on thread zero, preserving the first failure
and the reduction order seen by ADMM. A per-scene hash table with twice the
contact capacity replaces the quadratic old-contact scan. The key is the
oriented body/geometry pair (or ground geometry), which is unique in the current
single-witness contact representation. Hash collisions use linear probing and
full key comparison. The existing witness-distance/normal threshold still
gates reuse, including rejected-trial scratch state. Supporting multiple
witnesses per geometry pair in the future would require revisiting this key.

The modified kernels have zero compiler-reported stack bytes and spill
loads/stores. Queued support/contact/Hausdorff use 99/143/148 registers per
thread; query generation uses 70 and cooperative graph assembly 48 (previously
56). Queue loop bookkeeping increases some register counts despite reducing
wall time. No register caps or fast-math changes were introduced. Native and
Python CUDA regressions pass, including capacity changes, reordering, reused
slots, completed-job isolation, overflow and rejected trials. A 136-contact
synthetic case also fills the configured contact capacity, exceeds one graph
block, drains multiple support queue waves, compares its initial evaluation to
the CPU, and checks repeat/mixed-batch warm solves. Compute Sanitizer
memcheck, racecheck, initcheck and synccheck report no errors on the native
posegen suite. Nsight Compute hardware counters remain unavailable because of
driver performance-counter permissions; zero spills does not establish optimal
occupancy or eliminate warp divergence.

## Step 6: consumer integration and CUDA Graph replay

The current stacking-apps adapter runs the four-stage schedule on a reusable
128-job workspace, retaining per-candidate pose/gap feedback. Its current policy accepts usable
iteration/precision-limited stages and rejects failed candidates without CPU
pose retries. Groups of 32 force sweeps now use a cached CUDA Graph in core, preserving
kernel order, stopping criteria, and progress-check cadence. The implementation,
controlled batch-size comparisons, CPU retry measurements, and equal-budget
multi-step searches are documented in [Step 6 validation](gpu-step6.md).

Graph replay and batching preserve the previous GPU outputs in the tested
workloads. The user accepted the observed candidate-acceptance difference for
the GPU-only path (30/128 CPU versus 27/128 GPU in the fixed recorded22 replay).
Exact CPU parity is not required to proceed; physical checks remain unchanged,
and batch-capacity changes still require identical GPU outputs. Large-pool
throughput measurements are recorded in [Step 6 validation](gpu-step6.md).
Simulation still runs on CPU.

The consumer batch coordinator now prepares placed-stone bounds and active-floor
geometry once per input state within a call, with no persistent scene cache.
The [sequential measurements](gpu-step6.md#implemented-batch-local-scene-reuse)
reduce the 512-proposal recorded22 GPU pipeline from 7.26 s to 5.24 s while
preserving recorded outputs. This approximately matches the current 12-worker
CPU wall time on that pool; accepted-candidate throughput still differs.

A subsequent [2,048-proposal capacity sweep](gpu-step6.md#capacity-scaling-beyond-512)
finds diminishing returns: recorded22 takes 21.20 / 20.27 / 23.53 seconds at
capacities 512 / 1,024 / 2,048, versus 20.67 seconds with 12 CPU workers.
GPU outputs remain identical across capacities, while observed process VRAM
rises from 3,048 to 11,774 MiB. Larger batches alone do not establish a CPU
speedup.

The [native traces](gpu-step6.md#native-scalability-profiling) now attribute
88.3% of kernel time at capacity 2,048 to force sweeps. Body updates grow from
4.21 seconds at 1,024 to 7.45 seconds at 2,048, while collision-query time falls.
Transfers take about 21 ms; the large copy-API times chiefly wait for preceding
GPU work. Active-force scheduling and body-update memory accesses are the next
targets. A contact-capacity-only reduction gives about 1.2% lower pipeline
latency on the dense pool and preserves outputs, so padding alone is insufficient.

[Active-force scene compaction](gpu-step6.md#active-force-scene-compaction) is now
implemented at the existing progress boundaries, preserving force state slots
and arithmetic. Cached smaller graph grids are used only when they remove
scheduled scene blocks; full grids retain direct indexing. Exact outputs match
at capacities 512 / 1,024 / 2,048. The 2,048-proposal empty pool improves from
2.875 to 2.294 seconds at capacity 2,048, while recorded22 improves only from
23.525 to 22.935 seconds and is roughly unchanged at smaller capacities.
[Force-sweep data reuse](gpu-step6.md#force-sweep-data-reuse) then removes
repeated invariant-term computation and traverses body force coordinates once
for all six auxiliary RHS components. Recorded22 latency falls by 7–10% across
these capacities, with identical recorded GPU outputs and no additional VRAM.
Capacity 1,024 remains fastest at 18.26 seconds for 2,048 proposals; capacity
2,048 takes 20.61 seconds. Larger dense batches still need further optimization.

[Tiled incidence storage and fused force tails](gpu-step6.md#incidence-layout-and-fused-force-tails)
then reduce recorded22 latency to 16.26 / 13.60 / 12.72 seconds at capacities
512 / 1,024 / 2,048. The largest tested capacity is now fastest. Incidence fields
are transposed within 32-entry tiles without duplicating state; at most 64 active
scenes use 256-thread scene blocks for the existing force-sweep groups. Recorded
GPU outputs remain identical and default workspace memory is unchanged. A
cooperative triangular-solve experiment gave no speedup and was removed.

A [refreshed host profile and contact-layout experiment](gpu-step6.md#refreshed-host-profile-and-contact-tiling)
finds repeated diagnostic copies in stacking-apps and retains tiled contact
storage in core. Recorded22 takes 14.45 / 11.95 / 11.01 seconds at capacities
512 / 1,024 / 2,048, with exact recorded GPU outputs and unchanged default
workspace bytes. The fresh pre-change capacity-2,048 control is 12.36 seconds.
Empty-scene performance is roughly unchanged. Subsequent
[host scene reuse and single result construction](gpu-step6.md#host-scene-reuse-and-single-result-construction)
reduce recorded22 capacity-2,048 time from a fresh 11.02-second control to 9.26
seconds, with identical GPU outputs. Mixed pooled replay falls from 1.49 to 1.36
seconds. Result ownership and per-branch isolation are preserved. An exactly
diagonal force-weight specialization was tested and removed because its paired
timings did not establish a useful gain.

Subsequent [parallel graph selection](gpu-step6.md#dsf-lifetime-experiments-and-parallel-graph-selection)
reduces a fresh recorded22 capacity-2,048 control from 9.25 to 8.89 seconds.
Graph kernel time falls from 0.552 to 0.210 seconds, retaining contact/incidence
ordering and exact frozen GPU results. Connectivity unions stay ordered; pair
validation, contact compaction and incidence ranking run cooperatively. Four
DSF register-lifetime variants were investigated and reverted because they
changed outcomes, introduced stack storage, or failed to show a useful gain.

An [actual mixed-frontier validation](gpu-step6.md#mixed-mcts-frontiers-and-larger-proposal-populations)
adds a different constraint: current MCTS submissions often contain only 2–29
proposals. On 287 recorded requests from 22 parent scenes, preserving those
submission boundaries takes 8.40 seconds on CUDA; pooling them offline takes
1.49 seconds, versus 1.73 seconds for pooled CPU workers. GPU outputs match
exactly across layouts and capacities. This supports heterogeneous batching,
but the offline gain cannot be treated as a live-search speedup.

Two-seed equal-budget searches also test a 512-proposal GPU root CEM population
instead of 96. Selected immediate reward and IoU increase in both seeds, while
fewer candidates receive simulation evaluation. Deeper-node proposal budgets
remain constrained by child allowances. Separating proposal count from retained
children is the next application-level batching experiment; longer-horizon
search quality remains to be established. Production search defaults are
unchanged.

## Implementation sequence and acceptance evidence

Step 1 now has an [implemented capture harness and CPU baseline](../benchmarks/README.md).
The corpus covers both consumers, a recorded 22-stone excavator scene, a
synthetic ten-body grid, and a labeled 30-stone excavator stress scene; its observed maxima are not production
capacity guarantees.

| Step | Deliverable | Evidence required before proceeding |
| --- | --- | --- |
| 1 | Frozen workload capture and timing in core/apps | Distributions of scene, geometry, pair, contact, incidence and iteration counts; serial and current threaded CPU baselines |
| 2 | Optional CUDA target, model packing, checked workspaces | CPU-only build unaffected; install/export/Python capability checks; padding and overflow behavior |
| 3 | DSF support, narrow phase, derivatives, target support | CPU and finite-difference agreement across frames, offsets, scale, sharpness and degeneracies |
| 4 | Batched graph ADMM on frozen contact graphs | Forces, objective, cone feasibility, residuals, beta changes and warm starts agree within declared tolerances |
| 5 | Complete batched posegen including objective and outer loop | Final poses, objective components, convergence diagnostics, rejection handling and four-stage consumer outcomes |
| 6 | Graph capture and batching in stacking-apps | End-to-end generation gain including uploads, retries and downloads; PMBS quality under equal time budgets |
| 7 | Batched 3D, then 4D SubADMM rollouts | Existing simulation regressions plus long-horizon drift, stability and consumer acceptance agreement |

For numerical verification, use the existing CPU solvers as the reference and
independently check physical residuals. Include ground-only placement, stacked
contacts, targets, boundaries, disconnected components, multiple geometries,
candidate ID permutations, mass ratios, coincident centers, near-separation,
and changing contacts. Check analytical derivatives against finite differences
where the selected contact feature is smooth; report feature switches rather
than interpreting nonsmooth differences as a CUDA arithmetic error.

Batch-specific checks cover padded versus unpadded equivalence, one job versus
the same job in a mixed batch, request reordering, rejected trials, reused
slots, scene/config cache invalidation, capacity overflow during an iteration,
and asynchronous resource lifetimes. Run CUDA memory/race diagnostics before
kernel fusion. CPU/GPU outputs need declared tolerances, not bitwise equality
under different reduction orders.

Measure cold upload and warm execution separately, but publish the full
application wall time. Record jobs/second, median and tail latency, time per
collision/force/objective phase, iteration distributions, memory use, fallback
frequency, completed rollouts, and accepted placements. Compare against the
existing threaded CPU evaluator as well as serial CPU. Use fixed candidate
sets to isolate solver throughput and equal-time MCTS trials to assess search
quality. Do not extrapolate cuDSF's isolated collision benchmark into an MCTS
speedup.

The first complete milestone is batched posegen on the RTX 5060 Ti with the
current mathematical behavior, bounded memory, explicit failures, and measured
consumer throughput. The same infrastructure then supports GPU SubADMM without
merging solver state into core or duplicating the canonical scene model.


## Compact simulation sample storage

Simulation now stores historical samples in owned job/phase numerical buffers,
with canonical FP64 poses, motion and mobility. It constructs final and failure
SceneSnapshots as before; historical C++ `sample.snapshot()` (Python
`sample.snapshot`) reconstructs a canonical snapshot on demand. The buffers
retain their scene/model references and survive later simulator calls or its
destruction; they never alias reusable CUDA scratch storage.

Python `result.sample_poses(entity_id)` returns an owned N-by-7 FP64 array;
`sample_times` and `sample_count` expose timing and count without constructing
sample snapshots. Explicit quaternion normalization followed by `pose_t`
normalization matches the prior snapshot path exactly. GPU kernels, downloads,
sampling policy and final snapshots are unchanged. C++ callers of the former
sample snapshot field need to use the snapshot method and rebuild.

The stacking-apps consumer uses bulk pose histories and defers Python pose-list
construction. A matched nine-stone/49-inventory, 1024-iteration search measured
175.74 to 164.30 seconds (6.054 to 6.476 evaluated nodes/s), with identical tree
hashes, selected rewards and sample/step counts. Native wrapper time stayed near
42 seconds, so this result does not establish faster GPU kernels. It is a
single-seed application measurement. The native simulator regression and bulk
sample tests pass; 80 recorded pose/motion/time/metric arrays match exactly
between the original and compact-storage binaries.


## Pose-generation query and force-loop launches

The `queries` kernel assigns one warp per job. Lanes test 32 geometry pairs at a
time; ballot ranks assign query slots and queue entries in the same order as the
former serial body/geometry loops, including capacity-overflow reporting. Support,
contact and Hausdorff queues now drain in one launch: each query writes only its
own result, so a job's Hausdorff query overlaps its contact queries.

Once at most `force_tail_limit` force jobs remain, one tail launch runs all of the
remaining sweeps. Each block already stops at its job's convergence or iteration
limit, so the per-32-sweep progress readbacks in that phase are removed. Larger
active sets keep the graph path and its progress checks.

Replaying all 26 pose-generation calls (2627 jobs) captured from the stacking-apps
nine-stone search gave identical poses, costs, statuses and diagnostics. With the
application's 256-job chunks, native time fell from 19.30 to 15.66 seconds.
Including the larger chunks, blocking readbacks fell from 62320 to 16333. See stacking-apps
`docs/excavator-planning.md` for the end-to-end measurement.


## Constraint solve and contact-query parallelism

The SubADMM `solve` kernel spends each iteration in contact projection, per-body
velocity solves, auxiliary/dual updates and a block reduction. Phase timing on
real excavator search batches showed the lane-zero triangular solves reading the
factor and right-hand side from shared memory one dependent access at a time.
Lane 0 now keeps the factor and solution in registers, using the same operations
in the same order, which cut the velocity phase from about 6000 to 3400 cycles
per iteration. The barrier after the block reduction is removed: the reduction's
internal barrier already orders the reads that thread 0's status update follows,
and the remaining barrier publishes the status and protects reduction scratch.

`simulation_contacts` drains each job's contact queue with 16 blocks instead of
4; every query writes only its own result. Replaying 1275 recorded placements
gave identical results with native time falling from 32.10 to 27.75 seconds.
The iterative 4D friction projection remains about a quarter of each iteration.

## GPU grasp sampling

`sample_grasps` refines 30 to 120 seeds per pass with `solve_grasp_pose`: an
augmented Lagrangian (ALM) around a 7-variable trust-region BFGS, one
evaluation per iteration. An evaluation runs hand kinematics, the hand/obstacle
clearance rows of every phase, the target contact terms, and an optional
force-closure subproblem over five disturbance wrenches.
`CudaGraspRefiner` (`include/stacking_core/planner/cuda_grasp_refiner.hpp`)
runs every seed of one or more problems as GPU lanes, all lanes in lockstep,
entirely in FP32 on the device. A lane depends on no other lane, so batching
problems changes no result. Each final grasp is evaluated on the CPU in FP64 through the
shared result builder, so status, score and contacts keep their CPU meaning.

### CPU groundwork

- Exact culling. An obstacle row whose bounds prove
  `gap > margin + 2 max(obstacle duals) / beta + 1e-9` stores that negative
  margin and a zero Jacobian: it stays inactive and keeps a zero multiplier
  under its true value too, so the ALM is unchanged. Rows stay dense and in
  order. With the force-term reuse this made CPU refinement 4.4x (tabletop) and
  4.9x (excavator) faster, bitwise identical.
- `cone_admm` force solver (`grasp_force_solver_e`). The default
  `penalty_newton` minimizes a soft friction-cone penalty by damped Newton.
  `cone_admm` solves the hard smoothed cone
  `sqrt(f_t1^2 + f_t2^2 + eps^2) <= mu f_n` with `0.5 rho |f|^2` by
  single-body ADMM: a Woodbury 6x6 force update, the lifted 4-D cone
  projection, and residual-balanced beta bounded to a factor of 10 per update.
  Its value has the envelope gradient `dF = [(F.n) I - n F^T] dn`. It is not
  posegen's multi-body graph ADMM: grasp force closure balances one body.
- The pose solve is a resumable lane (`grasp_lane_t`: start, propose,
  advance, finish), and evaluation splits into feature collection and
  assembly. Both refactors are bitwise identical on the corpora; the lane is
  the CPU reference of the device solver.

### Device round

Setup builds one workspace job per lane and phase of its problem. Problems
may differ in phases, rows and gripper: each lane carries its row counts,
lane buffers use the largest row count as their stride, and per-problem
tables (gripper, assembly constants, query templates, rows) are indexed by the
lane's problem. A job's view holds the phase scene, the closed hand, and open copies of the bodies that move with the
opening, with a fixed query list in the CPU row order: planes become `ground`
queries, DSF pairs `contact` queries, and the target pairs follow in the first
phase. One round, captured once as a CUDA Graph and replayed, runs:

1. `propose`: truncated CG trust-region step (one warp per lane).
2. Hand kinematics per lane and phase; hand poses go to the workspace, and the
   6x7 Jacobians are mapped to the first phase's grasp variables.
3. Culling (one warp per job): outward-rounded FP32 bounds and the lane's
   culling margin; survivors are compacted in query order into support and
   contact queues.
4. `launch_queued_queries`.
5. Assembly (one warp per lane): obstacle rows across the warp, target terms,
   score and force contacts on one thread. A query without `success` status
   makes its row NaN, so the trial is rejected.
6. The ADMM force kernel (one warp per lane and wrench), warm-started from
   the lane's previous solve unless its contact set changed, then the
   envelope value and gradient.
7. `advance`: gain ratio, transported BFGS update, radius, and the ALM round
   end (multipliers, penalty, culling margin).

The host checks the count of unfinished lanes every eight rounds.

### Numerical notes

- The solve has one identically zero equality row; the device keeps only the
  inequality ALM.
- A non-finite evaluation finishes a lane; the CPU solve would throw on its
  next proposal.
- Near convergence at large penalties, FP32 rounding decides the gain ratio:
  accept/reject decisions may flip when the predicted reduction is within a
  few ulps of the augmented objective. Truncated CG on BFGS matrices with
  condition numbers up to 1e8 legitimately ends at different inexact steps.
  Tests therefore check what defines a Steihaug step and the FP32 bound on the
  gain ratio, not vector equality.
- NVCC 13.0 silently miscompiles products whose operands are temporaries of
  7x7 or larger `mat_t` (for example `t * t * trans(t)` is zero for the 7x7
  identity); it dropped the transported term of the BFGS update. Taking
  `operator*` operands by reference fixes the minimal case only, so the lane
  kernel spells those products as loops. CUDA 13.4 compiles both observed
  cases correctly. A cross-compiler comparison found posegen, simulation,
  sceneid and grasp force unaffected: simulation, sceneid and the force solver
  are bitwise identical between 13.0 and 13.4, contact queries differ only in
  implicit derivatives (at most 3.2e-6 relative), and posegen keeps its
  aggregate outcomes.

### Validation

- `cuda-grasp-hand`, `cuda-grasp-assembly`: kinematics and assembly against
  `instantiate_hand` and `assemble_grasp_evaluation` (assembly objective
  3e-7, gradient 2e-6 relative).
- `cuda-grasp-lane`: 1,561 recorded CPU transitions replayed one by one, plus
  closed-loop solves driven by FP64 evaluations.
- `cuda-grasp-refiner`: one device evaluation against `evaluate_grasp`
  (objective 5e-7, gradient 4e-5, rows 2e-8 relative) and full solves against
  `solve_grasp_pose` (8 of 8 statuses agree).

### Measured results

On the corpora of [the grasp benchmarks](../benchmarks/README.md#grasp-sampling-workloads),
against CPU `cone_admm` with 20 workers, one pass per call is 0.94x on
tabletop and 1.49x on excavator; batching consecutive passes into calls of up
to 1,000 seeds gives 3.01x and 2.83x (2.83x and 3.45x against the Newton
default). Feasible counts and the score distribution match the CPU; per-seed
outcomes differ as much as a change of force solver changes them on the CPU.

The device is latency-bound at a pass's size (30-120 lanes): a round costs
300-400 us whether 120 lanes or a few stragglers remain, set by the slowest
contact query and the slowest ADMM job. Batching amortizes that cost; what
remains is that a batch runs until its slowest lane finishes (about 3,500
rounds per excavator batch while the median lane needs 471 iterations).
`sample_grasps` now uses the refiner through
`grasp_sampling_config_t::seed_batch_solver`, and `simulate_grasp` and grasp
recovery run on the device too; see
[GPU-mode pick-and-place planning](#gpu-mode-pick-and-place-planning). Still
open: a compact query result (each slot keeps a full 588-byte result).

## GPU-mode pick-and-place planning

`configure_cuda_pick_place(config, device)` switches `solve_pick_place` to GPU
mode. It sets batch-solver hooks on the direct and regrasp configurations; with
the hooks empty, every planner runs its CPU algorithm unchanged.

| Hook | Batched algorithm | Device solver |
|---|---|---|
| `direct.grasp_sampling.seed_batch_solver` | `refine_grasp_seeds` and the fallback grasps refine every seed or candidate as one batch and keep every result | `CudaGraspRefiner::refine` |
| `direct.grasp_simulation_batch_solver` | simulation refinement and the fallback grasps simulate every candidate as one batch | `CudaGraspRefiner::simulate` |
| `direct.joint_grasp_batch_solver`, `regrasp.joint_grasp_batch_solver` | `resolve_grasps_with_recovery`: IK on planner threads, then the first-phase and final joint grasp solves as one batch each | `CudaGraspRefiner::solve_joint` |
| `direct.motion_batch_solver` | candidates x 4 approach scales x 5 stages, one motion call per attempt per batch | `CudaMotionSolver` |
| `regrasp.motion_batch_solver` | handoff poses x legs x 4 approach scales x 4 stages, one motion call per attempt per batch | `CudaMotionSolver` |

`make_cuda_grasp_solvers` returns the three grasp solvers of one shared
`CudaGraspRefiner`, and one `CudaMotionSolver` serves both planners.

Two rules hold for every stage:

- A batched algorithm returns what its CPU algorithm returns for the same
  solver results. Speculative work (every approach scale, every handoff pose,
  every recovery candidate) is committed in the CPU's order: a candidate takes
  its smallest succeeding scale, handoff poses and candidates settle in order,
  and `max_candidates` stops the commit. Grasp refinement is the exception:
  the CPU's `max_candidates` early stop only saves work, and its threads keep
  the candidates in flight, so a batch keeps every result, as the CPU does
  with a worker per candidate. Keeping only the first one starved regrasp of
  grasps on the excavator. Plugging in the CPU batch solvers
  (`solve_grasp_pose_batch`, `simulate_grasp_batch`, `solve_joint_grasp_batch`,
  `solve_motion_batch`) reproduces the CPU algorithms bit for bit; the unit
  tests and gates check this.
- The device proposes in FP32 and an FP64 CPU check decides each result with
  the CPU's own code: `evaluate_grasp` for a refined grasp, a replay of the
  last simulation step for a simulated grasp, `finish_joint_grasp` for a joint
  grasp, and `finish_segment` for every motion segment. The device force term
  is always `cone_admm`, while the check uses the configured force solver;
  feasibility depends only on constraint rows, so a result keeps its CPU
  meaning.

### Scheduling

Regrasp speculation is limited where it costs CPU work: without a GPU joint
solver, grasp recovery runs on planner threads, so the regrasp scheduler admits
one handoff pose at a time; with one, it admits every pose at once. Direct
recovery resolves candidates in windows that start at one recovery batch and
double, replaying the CPU's batch-by-batch selection, so a run that succeeds
early recovers no more than the CPU does.

### Device solvers

- Motion: `CudaMotionSolver` optimizes every segment of a batch as one lane,
  the FP32 counterpart of the CPU's projected, preconditioned FISTA with the
  per-key PHR ALM. One round, captured as a CUDA Graph, runs the robot
  kinematics of every sample, multiplier-gated exact culling into 96 query
  slots per sample ([motion culling](motion-culling.md)), the queued contact
  queries, collision assembly, and the lane step. The host keeps goal IK, path
  initialization and the FP64 final check of each segment.
- Joint grasps: a joint lane drives a grasp lane. It writes its trial's
  phase-0 grasp (robot forward kinematics) into the grasp lane, whose
  kinematics, culled queries, assembly and force fill the usual 7-D rows; the
  joint lane maps them through the grasp map, adds joint-limit and consistency
  rows, and takes the trust-region truncated-CG step on the Gauss-Newton model
  `G^T (beta sum J J^T) G` with both ALM penalties. Rows stay 7-D.
- Grasp simulation: each step gathers the contacts within margin in
  `evaluate_grasp_dynamics_contacts` order from the grasp-lane queries, and
  warp lane 0 runs the projected Gauss-Seidel sweep matrix-free, keeping
  `w = J^T impulse` so the CPU's sweep order needs no 3n x 3n matrix. A lane
  with more than 128 simultaneous contacts is simulated on the CPU.

### Latency work

Small batches made the GPU latency-bound, so each round was measured with
Nsight Systems (graph nodes traced) and a host time breakdown
(`cuda_motion_profile_t`):

- Motion fallbacks were all FP32 contact queries reporting `ill_conditioned`
  on trial or extrapolated points; each re-solved its whole segment on the
  CPU. A failed trial is now a rejected step and a failed extrapolated point
  restarts the momentum; only a failed round start falls back.
- The motion lane step ran one thread per lane (63% of an excavator round).
  It and the sample kinematics now run one warp per lane and job
  (`warp_lane_t`), parallel over samples and joints.
- The ADMM force kernel waited, in almost every launch, for one job that ran
  1,000 iterations because FP32 stalled above `tol_rel`; solves now stop after
  three balancing intervals without a 1% residual improvement (mean 20
  iterations), and the matrix and right-hand-side sums reduce in one butterfly.
- Contact queries in grasp lanes start from their slot's previous normal when
  that result was separated (`cuda_direction_config_t::warm_start`). A
  penetrating pair can have several optimal directions, and warm-starting
  those changed grasp outcomes against the CPU.
- Culling bounds each obstacle geometry once per batch and each hand geometry
  once per job and round instead of per query.

| Round | Before | After |
|---|---:|---:|
| Motion, tabletop corpus | 0.277 ms | 0.193 ms |
| Motion, excavator corpus | 0.134 ms | 0.085 ms |
| Grasp and joint lanes, excavator | ~880 us | ~580 us |

### Measured results

End to end on excavator placement plans (one run per plan and mode, app
configuration, idle GPU; [benchmarks](../benchmarks/README.md#gpu-mode-pick-and-place)):

| Plan, step | CPU | GPU | Speedup | CPU: grasp generation (recovery IK) / simulation / motion | GPU: grasp generation (recovery IK) / simulation / motion |
|---|---:|---:|---:|---|---|
| 260611_1, 1 | 12.3 s | 1.8 s | 6.8x | 6.7 (3.6) / 5.2 / 0.4 s | 1.4 (0.0) / 0.2 / 0.3 s |
| 260611_1, 2 (direct fails, regrasp) | 210.6 s | 40.3 s | 5.2x | 115.9 (77.4) / 5.9 / 88.8 s | 20.0 (8.6) / 1.4 / 18.9 s |
| 260707_1, 1 | 4.7 s | 1.7 s | 2.7x | 3.4 (0.0) / 1.2 / 0.1 s | 1.2 (0.0) / 0.2 / 0.4 s |
| 260707_1, 2 | 11.1 s | 3.6 s | 3.1x | 7.5 (4.8) / 3.5 / 0.1 s | 2.5 (1.0) / 0.7 / 0.4 s |

On the frozen motion corpora, which keep the CPU's call dependencies, GPU
replay is 1.5x faster than 20 CPU workers on tabletop and 0.55x on excavator,
whose retries and handoff poses are dependent steps there; tabletop and
excavator statuses agree with the CPU on 1,425 of 1,426 and 3,534 of 3,578
calls.

Device IK for motion path initialization was evaluated and rejected. On the
tabletop corpus it moved 0.76 s of host time to 1.46 s of device time
(parallel-seeded) or far more (sequential, one thread per segment): a wave
waits for its slowest IK, and a non-converging solve runs at least the
50-iteration stall limit with forward kinematics on one GPU thread.

