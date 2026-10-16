# Scene identification design

Status: working CPU baseline. Scan/gap evaluation, ICP and physical proximal
steps, a shared contact-cone QP engine, outer pose consensus, per-stone
evidence diagnostics, placed-stone fit gates, and an accepted-scene snapshot
are implemented.
`identified` means the current numerical gap screen and configured gates
passed; application rollout and review are still required. The physical
gradient is the envelope gradient of the minimized force cost at the converged
force solve, within a fixed contact set; trial steps re-solve forces, including
contact topology changes. Exact correspondence ties conservatively stop the
ICP block, and the current narrow phase has no convergence certificate.
The optional `stacking-core::sceneid-cuda` now keeps scan/model samples resident,
rebuilds a cutoff-sized spatial hash on the GPU for changing poses, and can
drive the full CPU-pose SceneID solver. CUDA ground queries accept arbitrary
plane normals and offsets, and contact checks inspect status and termination.
The final SceneID gap gate remains the CPU numerical narrow phase; independent
near-threshold contact certification and captured-stack qualification remain.

## Purpose and boundary

After a placement, estimate the poses of the *expected* stones in a scanned
stack, then return a scene that can be used for simulation and replanning. The
scan supplies surface evidence; DSF geometries and inertial data supply the
physical model. The solver does not discover stone identities or replace the
application's scan acquisition, coarse registration, operator review, or
replanning policy.

The input is one immutable `SceneSnapshot` through a `SceneView`. Its frame,
entity IDs, body models, and physical mobility remain canonical. The view
selects every placed stone and its fixed ground plane. A previously identified
but now occluded stone is still an optimizable stone with a pose prior; its
previous identification does not make it an intrinsically static body. The
output is proposed pose updates and, only when the physical checks pass, a
new owned snapshot. No solver state becomes a second scene of record.

## Evidence from the existing code

| Source | Useful behavior | Limit to address |
| --- | --- | --- |
| `diffsim/src/sceneid/icp.cpp` and `eval.cpp` | Assign each observed point to at most one registered model; use a distance cutoff and Huber ICP loss. | The loss scales with raw point count, hidden stones have no pose prior, and the rotation Jacobian uses a world increment while the update uses a body increment. |
| `diffsim/src/sceneid/force.cpp`, `graph/graph.ipp`, and `solve.cpp` | Couple bodies through DSF contacts, gravity, friction cones, and force equilibrium. | Penetration is a soft cost. Ordinary scene edges do not apply positive-gap force suppression in the graph. Per-body steps have no joint acceptance test, and the result has no physical validity status. |
| `src/posegen/objective.cpp` and `force_graph.cpp` | Supply current DSF contact derivatives, graph ADMM force solving, warm starts, and a trust-region pose update. | The objective and force graph designate one candidate; other contacts are cached and their poses cannot move. The default `k_comp` is zero, so a force solve alone cannot certify support at zero gap. |
| `stacking-planner/perception/sceneid_runtime.py` | Supplies planned or previously identified poses and a calibrated scan. | The present live defaults skip both ICP initialization and the SceneID physics solve; it is not a physical-validity baseline. |
| `stacking-apps` scene capture and planning code | Supplies a reviewed, hashed RGB PCD, stable entity IDs, DSF body models, and a canonical scene builder. | Capture is observation only today. Search uses stack-local coordinates, the PCD uses `base_link`, and identified stones are currently frozen by a simulation policy in the app. |

Do not migrate the deprecated `poseinit` module. Keep visual surface evidence
separate from the core `Geometry` hierarchy: `DsfVertGeometry` remains the
collision/physics model, and a sampled triangle-mesh surface is an input to
this solve only. The visual mesh and DSF model may differ; a low ICP residual
is not evidence of a valid DSF stack.

## Proposed public contract

Add a sibling `stacking-core::sceneid` target that depends on
`stacking-core::core` and the reusable contact-force machinery extracted from
`posegen`. Its Python binding accepts NumPy `N x 3` observations and model
surface samples, following the existing pose convention `[x,y,z,qx,qy,qz,qw]`.
The names below show the intended shape, not a compatibility promise to
`diffsim`.

```cpp
struct sceneid_surface_t {
  // Samples of the known triangle mesh, in its own immutable mesh frame.
  pose_t body_from_surface;
  Matrix3X points_surface;
};

struct sceneid_stone_t {
  EntityId entity;
  std::shared_ptr<sceneid_surface_t const> surface;
  // Uncertainty of the starting pose, in metres and radians. The prior is
  // finite even when this stone is completely hidden in the new scan.
  Scalar translation_sigma;
  Scalar rotation_sigma;
};

struct sceneid_observation_t {
  FrameId frame;
  Matrix3X points;                 // 3 x N, in the scene frame
};

struct sceneid_problem_t {
  SceneView scene;
  sceneid_observation_t observation;
  geometry_instance_id_t ground;  // a fixed PlaneGeometry in scene
  EntityId placed;                 // stone just placed and now scanned
  std::vector<sceneid_stone_t> stones;
};

class SceneIdentifier {
public:
  explicit SceneIdentifier(sceneid_config_t config);
  [[nodiscard]] sceneid_result_t solve(sceneid_problem_t const& problem);
};
```

Every listed stone is pose-optimizable, including old occluded stones. The
initial scope requires every other body in the view to be a stationary support;
the ground entity must be among them and have static mobility. `placed` must
name a stone in `stones`. All placed stones must be listed, even when they
have no current scan evidence. Each stone must have DSF collision geometry
and positive inertial mass. The observation frame must equal
`scene.frame()`; the caller performs any calibrated camera/base/world/stack
transform before the call. The surface transform makes mesh-to-body alignment
explicit. Validate IDs, frames, finite points, normalized poses, nonempty
model surfaces, and positive prior uncertainties, scan noise scale, Huber
threshold, outlier cutoff, and reference scan-point count before solving.

`sceneid_config_t` needs an observation noise scale, ICP outlier cutoff and
Huber scale, a reference scan-point count per visible stone, fit/evidence
thresholds, a pose-consensus penalty and stopping tolerances, iteration limits,
the force-solver settings, dimensionless weights for soft force equilibrium,
complementarity and force regularization, and a penetration tolerance.
Distances are metres in the scene frame; gravity is a vector in that frame.
This is a separate configuration, rather than `posegen_config_t` with its
scalar gravity and synthetic ground. Platform profiles resolve the values
because tabletop and excavator models have different scales. There is one
typed scene-identification solve; no string-selected ICP-only or physics-only
mode.

`sceneid_result_t` contains an explicit status (`identified`,
`invalid_problem`, `insufficient_observation`, `physically_infeasible`,
`poor_fit`, `iteration_limit`, or `numerical_failure`); proposed `EntityId -> pose_t`
updates when available, including failed solutions for review; per-stone
correspondence count, observed coverage, fit RMSE,
prior displacement, and an observability indicator; and contact/force
diagnostics described below. Include outer primal/dual pose residuals, ICP
proximal stationarity, step norms, and the nested force-solver status. Its
`snapshot` is present only for `identified`: the pose copies agree at the
requested tolerance, the newly placed stone has qualified evidence and fit,
and the numerical nonpenetration check passed. Here `identified` means an
evidence-qualified, collision-safe pose estimate at the configured DSF
tolerance. It does not assert static equilibrium. The snapshot is a candidate
for the application's rollout and review, not an automatic replanning handoff.
It copies the **entire underlying** `SceneSnapshot`,
including bodies outside the view, and applies updates by stable entity ID.
IDs, models, and mobility stay unchanged. Under the explicit precondition
that acquisition happened after the stack settled, it sets the estimated
stones' motion to zero; a single PCD cannot measure velocity. Other bodies'
motion is preserved. The result does not change an entity's dynamic or static
mobility role for later simulation. Before returning a snapshot, check its
estimated stones against all other bodies in the full snapshot; reject a
nearby omitted collider as an invalid problem instead of silently excluding
it from the solve.

## Optimization

### Surface evidence and occlusion

The application samples each known triangle mesh once in its catalog frame,
with a density tied to the scan resolution, and passes the samples with
`body_from_surface`. The module builds a nearest-neighbor index per immutable
surface using an established CPU search library scoped to the `sceneid`
target. Sampling is an approximation to closest-triangle ICP; its accuracy
must be measured against the commissioned meshes before deciding whether an
exact triangle query is needed. Neither sampling nor ICP uses DSF vertices as
visual evidence.

Crop/remove robot and table observations in the application; the solver must
not explain those points as stone surfaces. Fix that eligible point set before
optimization. For each observed point, find the nearest sample on each nearby
body and assign it to the lowest-cost stone or to a fixed-cost outlier branch.
This assigns each point to at most one stone while keeping the scan objective
defined when correspondences change. With `p_j` an eligible observed point,
`m_ik` a body-frame mesh sample, `T_i(x_i)` its scene pose, `sigma` the scan
noise scale, and `rho_H` the Huber loss with dimensionless threshold `delta`,
use

```text
L_scan(x) = (1/N_ref) sum_j min { c_out,
                                min_i,k rho_H(||T_i(x_i) m_ik - p_j|| / sigma) }
c_out = rho_H(d_cut / sigma),   N = number of eligible observed points
```

If `N = 0`, return `insufficient_observation` before evaluating this loss.
The cutoff is an outlier **cost**, not a rule that removes rejected points at
zero cost. At an exact cutoff tie, prefer the model branch. Equal-cost model
assignments get a deterministic tie break, but all tied branches must be
checked before declaring proximal stationarity. Ambiguous matches count as
weak evidence. `N_ref` is the positive number of points expected from one
visible stone at the commissioned scan resolution, fixed by the platform
profile independently of current inlier assignments. It keeps each visible
stone's scan scale comparable to its prior/physics scale as the stack grows.
Keep the scan crop and `N_ref` fixed during a solve. Do not divide by the
current inlier count: that would change the optimized objective as points
enter or leave. Correspondence recomputation makes this robust ICP,
initialized by planned or coarse registered poses. A large
rotation or translation error can require multiple coarse hypotheses from the
application; this joint solve is local.

The solver does not penalize unobserved model faces, so occlusion does not
pull a hidden stone toward the camera. Count, spatial spread, and conditioning
of the ICP pose information determine whether a pose is actually observed; a
nearby-point count alone is insufficient. Report observed coverage as inliers
divided by points in that stone's fixed initial proximity crop; report it as
undefined for an empty crop. This is an evidence diagnostic, not a
probability or a visible-area estimate. Weak pose-information directions,
including those from a small visible patch, remain prior-dominated and are
reported as partial evidence. For a local right body-frame rotation increment
and scene-frame translation increment, `T_i(x_i) m = R_i m + t_i` has Jacobian
`[I, -R_i [m]x]`. With the fixed rotation chart used below, multiply the
rotation block by its SO(3) right Jacobian. This fixes the legacy
rotation-frame mismatch. A stone with no usable evidence has a constant scan
cost locally and remains in the coupled physical solve through its finite
pose prior. The prior penalizes translation from the starting snapshot and
`Log(R_initial^T R)` rotation, scaled by the stone's uncertainties. It fixes
unobserved degrees of freedom without claiming that the new scan measured
them.

### Physical coupling

Use `bounding_volume_broad_phase`, `bounding_volume_middle_phase`, and
`compute_diffable_contact` to form DSF/DSF features for every relevant stone
pair. Use the fixed `PlaneGeometry` for ground contacts; there is no second
ground-height value inside SceneID. A pair feature has one signed gap
`g(q)` (positive separated, negative penetrating) and derivatives with
respect to **both** body poses. Include all convex components of each stone.

Extract a small internal `contact_force_problem_t` and friction-cone solver
below both posegen and SceneID; simply moving the existing `ForceGraph` is
insufficient because it stores one candidate and uses posegen-specific
settings. Keep `PoseGenerator`'s public single-candidate problem and behavior
while it adopts that shared solver. SceneID assembles its own contacts and
generalizes the force problem to all stones. A fixed support transmits a
reaction but has no equilibrium residual. Each stone's gravity wrench must
use the full frame-vector gravity and `body_from_inertial` centre-of-mass
offset, as `Simulator` does. Ground contacts use the actual plane pose and
material friction, instead of posegen's scalar ground height and synthetic
ground friction. Include both endpoint derivatives of contact gap **and**
both endpoint wrench Jacobians in the joint gradient and local Hessian model.

Admit potential contacts within an outer support band. Give them full force
activity near contact and taper their wrench contribution smoothly to zero
across the outer part of that band. Positive-gap force suppression is a
**soft complementarity cost** on every SceneID contact, not just one
candidate. The positive force regularizer described below drives a force to
zero as its contact activity vanishes; only then remove that contact. This
avoids a jump in the minimized physical cost at the admission boundary.
Report force at separated contacts as a diagnostic. Contacts and warm starts
are keyed by entity and geometry IDs, and rebuilt when their topology
changes. The shared cone solver is initially 3D, as in posegen. The structural
simulator can use 4D torsional
contacts, so this soft static-force cost is not identical to downstream
simulation and may bias poses away from scenes it supports. Measure that
difference in replay before considering a 4D extension. Refactoring the
shared code must preserve posegen numerical regression results.

### Consensus pose updates

Use the proposed split as the **outer** pose solver. Let `x` hold the ICP poses,
`z` the physical poses, and `lambda` a consensus covector for each stone. Both
pose copies are updated in one local six-dimensional chart around a shared
seed: translation increments in the scene frame and right rotation increments
in the body frame. The chart only parametrizes each local solve; it does not
define the consensus difference. For each stone, use
`r(x,z) = [t_x - t_z; Log(R_z^T R_x)]`. The translation component is in the
scene frame, while the rotation component lies in the body Lie algebra
`so(3)`. Its multiplier lives in the corresponding fixed, trivialized dual
`(R^3_scene + so(3))^*`. Let `W = diag(I/L^2, I)` balance translation at body
length `L` and rotation in radians. Keep rotations inside the log's smooth
local range; large errors require a better coarse pose hypothesis and a
restart. The pose prior remains anchored to the original input snapshot even
if collision restoration changes the shared seed.

Let `L_eq(z,f)` and `L_comp(z,f)` be normalized force-equilibrium and
positive-gap complementarity costs. Express contact forces `f` in local
contact frames, with `K` their friction cones, and define the reduced soft
physical cost as the **same** weighted problem solved by the nested force
solver:

```text
L_phys(z) = min_{f in K} lambda_eq L_eq(z,f)
                     + lambda_comp L_comp(z,f)
                     + (lambda_reg/2) ||f||_force^2
```

`L_eq` sums squared, normalized net force and torque residuals over every
optimizable stone. `L_comp` sums squared contact forces multiplied by the
squared positive part of `g_c(z) - eps_comp`, with fixed force and length
scales. A separated contact can therefore still carry force, but pays for it.
Keep `lambda_reg > 0` to resolve indeterminate forces and make disappearing
contact forces vanish at the support-band boundary. The friction cone is an
internal force-domain restriction; nonpenetration is the sole hard physical
constraint on poses. Do not solve forces with one set of weights and evaluate
or differentiate the pose block with another. With `L_scan` the robust
mesh-sample ICP loss and `L_prior` the finite pose prior, one outer iteration
is:

```text
x_next = argmin_x L_scan(x)
         + <lambda, r(x,z)> + (rho/2) ||r(x,z)||_W^2

z_next = argmin_z L_prior(z) + L_phys(z)
         + <lambda, r(x_next,z)> + (rho/2) ||r(x_next,z)||_W^2
         subject to every DSF/ground gap g(z) >= -penetration_tolerance

lambda_next = lambda + rho * W * r(x_next,z_next)
```

At fixed `z` and `lambda`, the first line is a manifold proximal problem
for `L_scan`. Its exact global minimizer is impractical
because model matches and outlier branches change. Solve it approximately
through local ICP surrogates, while retaining the **same** quadratic consensus
term. At inner iterate `x_h`, choose the active body/sample or outlier branch
for each point. For a matched point, set its normalized vector residual to
`r_j` and its Huber weight to `w_j = min(1, delta / ||r_j||)`, taking `w_j = 1`
at zero residual. Linearize the active rigid transform in the fixed pose
chart and solve a bounded quadratic step:

```text
Q_h(step) = (1 / (2N_ref)) sum_matched_j w_j ||r_j + J_j step_i||^2
            + <lambda, r(x_h,z) + J_cons step>
            + (rho / 2) ||r(x_h,z) + J_cons step||_W^2
            + (mu / 2) ||step||^2 + constant
subject to ||D step|| <= trust_radius
```

The constant makes the Huber surrogate equal the current capped scan loss at
zero step; active outliers contribute only to it. The damping `mu` stabilizes
the inner step and vanishes from its first-order condition at zero step. With
`R_i = R_seed Exp(phi_i)` and a body-frame sample `m_ik`, the additive
fixed-chart rotation Jacobian is
`-R_i [m_ik]x J_r(phi_i) / sigma`; the translation block is `I / sigma`.
`J_r` is the SO(3) right Jacobian. Holding matches and Huber weights produces
an upper bound on the capped scan loss if the exact rigid transform is used;
the Gauss-Newton linearization is only a local approximation. With matches and
outlier branches frozen, run the trust region on that smooth upper bound plus
the consensus terms, comparing only frozen costs with each other: accept a
step on a decrease, and grow the radius only when the actual decrease reaches
three quarters of the predicted one. Compute cost changes term by term so
decreases near the optimum stay above the rounding of the totals. Then
recompute all matches, which cannot increase the actual loss, and freeze
again. An unchanged assignment at a stationary point ends the block. An
unfinished block is still an inexact proximal step for the consensus, which
claims convergence only after a converged one. The
rotation block of `J_cons` in the fixed chart is
`J_r(Log(R_z^T R_x))^-1 J_r(phi_x)`. Shrink the trust
radius when that objective does not decrease. Continue the inner solve until
its proximal first-order residual is small enough for the outer tolerance.
At an outlier cutoff or model-assignment tie, probe descent directions
suggested by every active branch against the actual capped objective before
treating a zero selected-branch gradient as stationarity; a single branch can
hide a descent direction. An unresolved tie cannot justify an `identified`
result. One frozen-correspondence step is not an exact proximal operator. A
collapsed radius with a nonzero residual is stagnation. This is the ICP
[majorization-minimization idea](https://arxiv.org/abs/2007.07627) used as
an inexact consensus subproblem, without a convergence claim for the complete
nonconvex solver.

Put the prior in the physical block once. An occluded stone has no scan loss,
so its ICP copy responds only to the consensus term while its physical copy can move
jointly with its neighbours to remove penetration, restrained by its prior. The
prior `sigma` values describe placement and settling error, so they come from the
platform: `sceneid_tabletop_config()` uses 2 cm and 0.2 rad, and
`sceneid_excavator_config()` 5 cm and 0.2 rad with a larger consensus round
budget, since occluded stones settle slowly under the weaker prior. A stone the
scan constrains less than its prior at the seed (scan information trace below
the prior's) instead carries the occluded scales, 2 cm and 0.1 rad: held closer,
it no longer drifts under physics alone for many rounds, at a small cost in
accuracy for its neighbours. The scan cannot tell occlusion from cropping or
filtering without sensor poses, and need not: the weighting depends only on how
much the scan constrains the stone. A stone may override both scales, which is
how a caller expresses the prior's provenance, for example a pose from an
earlier identification. A prior much tighter than the placement error biases every
observed stone toward its prior; removing it leaves occluded stones and
unobservable directions undetermined. Normalize
ICP distances by scan noise, translation and rotation priors by their
respective `sigma` values, force residual by `mass * |gravity|`, and torque
residual by `mass * |gravity| * body_radius`. Scale complementarity by a
contact force and length scale as well. Normalize force regularization by the
same force scale. The soft-physics weights then compare dimensionless
quantities; calibrate them on held-out scans rather than reusing posegen's
numerical objective weights. `rho` is not calibrated: at the seed it is the
geometric mean of the average scan and prior stiffness per stone, both in the
`W`-scaled coordinates, which balances the two blocks it couples across scan
densities and prior scales.

If the initial scene penetrates, first restore it to a numerically feasible
shared seed by minimum prior-weighted pose changes against linearized gaps.
If restoration cannot find a feasible seed, return a failure. Initialize
`x = z` at the restored seed and `lambda = 0`. For each outer
iteration, the ICP block approximately solves the proximal problem above.
The physical block updates all stones together, queries all changing
contacts, solves the warm-started contact-force subproblem, and enforces
**only nonpenetration** as a physical inequality. Equilibrium and
complementarity remain soft costs. Differentiate the minimized `L_phys` at a
converged force solution within a fixed contact topology; re-solve forces and
compare the actual reduced cost before accepting a pose step, including when
contacts change. A failed force solve invalidates that trial. Reuse the
existing truncated conjugate-gradient step and the planner's inequality
augmented-Lagrangian form where appropriate, with distinct inner gap
multipliers. The physical consensus term penalizes disagreement with `x_next`;
it does **not** bound the change from the previous `z`. Therefore cap physical steps with a trust radius and accept only finite,
re-evaluated improvement. A collapsed physical trust radius is stagnation,
not convergence. Do not inherit posegen's acceptance of a NaN gain ratio.

Track the primal residual `||r(x,z)||_W` and a dual stationarity residual.
The latter compares the x-block's augmented consensus covector at the old
physical pose to the new Lagrangian consensus covector, both pulled back to
the same tangent at the new ICP pose. For a linear Euclidean constraint this
reduces to the usual `rho * W * (z_old - z_next)` residual. Also track scan fit, worst gap, net wrench,
physical step size, ICP proximal residual, and force-solver convergence. Keep
the outer `rho/u` separate from the force graph's internal ADMM parameters and
warm starts.
Update `lambda` only after both pose subproblems produced accepted finite
results. The multiplier is stored in the fixed trivialized dual space; no
transport is needed for this representation. The pullback into each changing
pose tangent uses the relative-log Jacobians.
Return the validated physical pose `z`, never an unvalidated ICP pose or an
average. Require primal and dual pose residuals, ICP proximal residual, and
physical step/stationarity checks to meet their tolerances before claiming
convergence; a small primal residual alone is insufficient. If consensus
remains loose, the force solve fails numerically, the
final scan fit is poor, or the gap constraint fails, return diagnostics without
a handoff scene. A large equilibrium or complementarity residual is reported
but is not, by itself, a hard failure.
The final fit gate matters: a conflicting scan and physical model can reach
consensus at a pose that explains the scan poorly. It bounds the placed
stone's inlier RMSE and the mean scan cost per observed point, both
independent of the point count, so one threshold serves scans of any density.

This is a local, inexact two-block consensus ADMM scheme. ICP nearest-neighbour
assignments, contacts, and force equilibria make the blocks nonconvex and can
change abruptly, so general ADMM convergence claims do not apply. The split
can damp disagreement between data and physics, but the trust radius, solver
failure handling, and final validity gate are what prevent unsafe handoff.
The [relative-log and Jacobian formulas](https://arxiv.org/html/1812.01537v9)
and [manifold augmented-Lagrangian formulation](https://arxiv.org/html/1901.10000v2)
motivate the dual-space representation; their convergence results do not apply
to this ICP and changing-contact problem.
The [standard ADMM update and residual definitions](https://web.stanford.edu/~boyd/papers/admm_distr_stats.html)
and [restricted nonconvex consensus analysis](https://arxiv.org/abs/1410.1390)
motivate the method; neither proves convergence for this scene problem.

## Physical validity and result meaning

At the final poses, recompute every optimized/optimized and optimized/fixed
DSF component pair and every stone/ground gap, including pairs absent from
the last optimizer active set. Check fixed/fixed DSF pairs separately and
report any pre-existing invalidity; reject it if it is part of the stack.
Report the worst pair and depth. A snapshot passes the **numerical DSF gate**
only when all checked gaps exceed the configured penetration bound and all
geometry queries succeeded. Force-solver numerical failure prevents the
algorithm from claiming convergence, but force balance, complementarity,
and friction-cone residuals are diagnostics rather than hard physical
acceptance thresholds. Add a status-bearing validation query and, for
near-threshold pairs, independently retry the narrow-phase search from
multiple directions; the current local direction optimization has no
convergence status and cannot provide a mathematical certificate.
If the gap check fails, return proposed poses and diagnostics but no accepted
snapshot. This gate checks numerical nonpenetration for the supplied DSF and
ground models at the chosen tolerance. It does not establish static
equilibrium, certify the real meshes, or measure an occluded pose. An
unbalanced stone may move when the consumer simulates the scene; the short
downstream rollout before replanning checks that consequence. Report a
conspicuous support warning when the soft residuals or positive-gap forces
are large, while keeping nonpenetration as the sole hard physical gate. The
application blocks replanning if its rollout moves the stack beyond its
accepted tolerance.

Evidence status is separate from the nonpenetration check. A collision-safe
stone with insufficient correspondences is marked `prior_carried`, not newly
identified. A visible but poorly conditioned small patch is marked partial
evidence rather than a fully measured six-DOF pose. The application should
mark only evidence-qualified stones as newly identified, while retaining
prior-carried stones in a validated snapshot and showing their status during
review. A physically plausible solve without qualified evidence for `placed`
gets `insufficient_observation` and no handoff snapshot.

## Consumer handoff

For tabletop, the captured RGB PCD is in `base_link`, the simulation stack
scene has a plane at stack-local `z=0`, and `world_T_stack` locates that scene
in the world. Transform the cloud with the complete calibrated SE(3) chain
into the chosen snapshot frame; do not apply a height-only offset. Use the
existing `CoreSceneBuilder` entity IDs (`object_index + 1`) and ground entity
`0`. Mesh samples, DSF bodies, and initial poses must share the catalog body
frame and metres. Refuse inconsistent frame or asset provenance rather than
letting the optimizer absorb a model-alignment error.

Capture, identification, and acceptance are separate steps. Save the source
PCD/model hashes, frame transforms, initial scene revision, proposed poses,
fit/physics diagnostics, and the accepted revision. Display the proposal
against the scan and run a short settle/rollout with the actual downstream
simulation profile before offering it for operator acceptance. A rollout
that shows a large initial correction or fails numerically blocks handoff
and remains reviewable. On acceptance, construct the next search/planning
state from the validated snapshot, transform its poses into the planner's
frame, and replan from that physically observed branch. Clear a `Simulator`
warm start before using a scene unrelated to its preceding contact sequence.
The application's current policy that freezes every
`pose_identified_object_id` in later simulation must be revisited: an
identification label is evidence provenance, not an intrinsic mobility state.

## Implementation and verification order

1. Extract and test a reusable force problem/solver below posegen and SceneID.
   Add SceneID's vector gravity, COM wrench, actual plane, both endpoint pose
   derivatives, and active-gap handling without changing posegen's public
   single-candidate behavior. Preserve posegen's existing regression results.
2. Add the typed `sceneid` C++ target and Python binding. Start with robust
   mesh-sample ICP, its bounded proximal surrogate, finite pose priors, and
   joint pose updates on CPU. Test a changing nearest sample, a point crossing
   the outlier cutoff (including an exact tie), model-assignment ties, full
   occlusion, true scan-objective descent, a changing number of stacked
   stones with the same visible patch, and the fixed-chart rotation Jacobian.
   Existing optional CUDA geometry queries can be assessed after CPU
   correctness; their FP32 status/conditioning rules must not weaken the final
   physical gate.
3. Add collision restoration, gap-constrained refinement, final gap
   validation, soft-force diagnostics, and structured failures. Test an
   observed upper stone over an occluded lower stone where ICP alone
   penetrates; both poses must be allowed to correct. Also test
   separated-contact force, impossible
   fixed geometry, no observations, nonidentity rotation Jacobians, and a
   tilted ground/frame transform, COM offset, and an omitted collider in the
   underlying snapshot. Check the reduced force objective and pose gradient
   against finite differences, including admission-band transitions.
4. Connect the app's reviewed scan and mesh catalog through a common Python
   adapter, preserving source hashes and frame transforms. Replay saved
   captures before enabling state updates. Compare ICP fit, DSF penetration,
   equilibrium, and downstream short simulation/posegen behavior at tabletop
   and excavator scales. An accepted result must survive those checks without
   an initial penetration correction burst.

No current benchmark establishes universal thresholds for mesh sampling,
scan fit, DSF penetration, or wrench residual. Set them from commissioned
model/scan error and replay data, record them in each platform profile, and
make failures reviewable rather than silently returning an unsafe pose.

## Runtime progress logging

Set `SceneIdConfig.verbose = True` in Python (or `sceneid_config_t::verbose`
in C++) to stream flushed native progress to stderr. Logging defaults to off
and does not change solver decisions. CPU and CUDA-assisted solves report
ICP iterations, physical correction and restoration iterations, consensus
residuals, and final stage statuses with elapsed seconds. Individual force
solves are not logged. This is iteration reporting, not a percentage-complete
estimate.
