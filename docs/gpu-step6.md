# Step 6: apps batching, CUDA Graph replay, and acceptance measurements

**Policy update:** the current CUDA adapter no longer retries on CPU. It uses
finite outer-iteration-limited poses in continuation when the inner force solve
converged, and rejects unusable candidates explicitly. The measurements in the
original sections below describe the preceding hybrid policy; the GPU-only
follow-up at the end records the new behavior and its measurements.

Step 6's implementation and bounded validation are in place. The user accepted
the measured CPU/GPU candidate-acceptance difference for the experimental
GPU-only path; exact CPU parity is no longer a requirement for proceeding.
Batch-capacity changes must still preserve GPU results. The initial hybrid
GPU/CPU pipeline was slower than the 12-worker CPU baseline; the throughput
measurements below examine larger independent proposal pools. Simulation remains
on CPU, and the small search sample does not establish general quality parity.

The [machine-readable report](../benchmarks/results/cuda-step6.json) records
individual timings, binary/source identities, output hashes, retry counts,
search selections, and the three observed placement-filter disagreements.
These are local RTX 5060 Ti 16 GB / CUDA 13.0.88 Release measurements.

## Implementation

The [core pose generator](../src/posegen/cuda/pose_generator.cpp) captures the
existing group of 32 ADMM sweeps as a CUDA Graph and replays it between host
progress checks. Kernel order and device-side stopping criteria are unchanged.
A remaining group smaller than 32 uses direct launches, preserving exact force
iteration limits. One graph executable is cached per solver; changing the
submitted batch size rebuilds it. Device pointers and capacities remain fixed;
configurations and numerical state are read from device buffers. Capture uses
thread-local mode, errors propagate, and the executable is destroyed before
its workspace buffers on the owning device. This does not capture the complete
outer pose loop or change force reconstruction. A warmed 256-input excavator
Nsight Systems capture reduces host calls from 78,723 individual kernel launches
to 1,667 kernel launches plus 602 graph launches. The graph nodes execute the
original kernels; this is a launch-overhead reduction, not fewer ADMM iterations.

At the initial measurement, stacking-apps `CudaPlacementPoseSolver` propagated each candidate's
pose and gap through four continuation stages. It preserves explicit statuses,
uses precision-limited accepted poses when the force solve converged, and
restarted other failed candidates from the original proposal on CPU. Platform
filters decided placement acceptance. The GPU-only follow-up below replaces
that retry policy.

The adapter now allocates 128 jobs instead of 32: approximately **727 MiB** of
workspace, excluding model/runtime/graph allocations. This fits the excavator's
96-proposal CEM round without adding a user-facing option. Larger batches remain
chunked. A 256-job allocation was faster for a flattened 288-proposal replay,
but doubles the reservation and does not combine dependent CEM rounds. The
current CEM also submits some fresh/mutated proposal groups separately.

The stale app test and documentation assuming `backend: cpu` were corrected;
the platform's existing `backend: cuda` selection was preserved. The integration
from the other thread remains in the stacking-apps working tree.

## Exact-output regression and timing

The independent 512-input core regression still caps sharpness at 24 in memory.
Graph replay matches every exposed result field exactly against the pre-Graph
GPU binary. Median times are 1.075 s for tabletop and 0.745 s for excavator.

Apps tests use the **actual consumer assets and profiles**, without changing
sharpness, tolerances, weights or placement filters. Each frozen-proposal replay
has one untimed warmup and three timed repetitions. Timing includes height
initialization, four-stage continuation, uploads/downloads, CPU retries and
placement filters. It excludes inventory/solver construction and proposal
capture. CPU uses the configured 12 workers; GPU retries execute serially.
CPU call-duration sums overlap across workers and must not be added to wall time.

For the empty scene, a seeded CPU search supplies 288 frozen CEM proposals:

| Backend | GPU capacity | Median generation time | CPU retries | Accepted by placement filters |
| --- | ---: | ---: | ---: | ---: |
| Previous GPU, direct launches | 32 | 3.413 s | 169 | 288 |
| GPU, Graph replay | 32 | 2.782 s | 169 | 288 |
| GPU, Graph replay | 64 | 2.213 s | 169 | 288 |
| GPU, Graph replay | 128 | 1.881 s | 169 | 288 |
| GPU, Graph replay | 256 | 1.672 s | 169 | 288 |
| CPU, 12 workers | — | 0.329 s | — | 288 |

All GPU variants preserve the recorded poses, constraint values, convergence
flags, stage statuses, retry reasons and filter decisions exactly. The 169
retries comprise 167 iteration limits and two geometry failures. Their serial
CPU execution consumes about 0.93 s. Identical acceptance counts do not imply
identical CPU/GPU poses: the maximum translation difference is about 43 mm.
Retry results match CPU poses exactly on these frozen inputs.

The retained **22-stone scene** supplies 128 frozen platform-sampler proposals:

| Backend | GPU capacity | Median generation time | CPU retries | Accepted by placement filters |
| --- | ---: | ---: | ---: | ---: |
| Previous GPU, direct launches | 128 | 5.274 s | 22 | 31 |
| GPU, Graph replay | 32 | 7.254 s | 22 | 31 |
| GPU, Graph replay | 128 | 4.909 s | 22 | 31 |
| CPU, 12 workers | — | 1.405 s | — | 30 |

The three GPU cases again have exact output agreement. Graph replay saves 6.9%
at capacity 128; increasing the Graph-enabled capacity from 32 to 128 saves
32.3%. The 22 CPU retries comprise 17 iteration limits and five geometry
failures, costing about 1.99 s. GPU calls cost about 2.14 s, leaving roughly
0.78 s for surrounding Python initialization, problem construction and filters.

There are **three CPU/GPU acceptance disagreements**, not just one: GPU gains
two candidates and loses one. The differences already exist before Graph
capture. One CPU result fails the active-floor height check and its GPU result
passes; another CPU result fails the gap check and its GPU result passes; one
CPU-accepted result fails the GPU active-floor connectivity check. Two of the
GPU results are precision-limited; the third reports convergence. Translation
differences have median 2 mm, p95 210 mm and maximum 622 mm. The gate therefore
cannot be closed simply by allowing precision-limited poses or matching counts.
Placement-filter acceptance here is separate from physical simulation validation.

## Equal-budget search checks

We ran two seeds with three successive placements each, using the current
49-object inventory and profiles. Both backends received the same 15-second
soft limit per search, a 100,000-iteration cap, and 3.75 seconds reserved for
final validation. The initial-depth-one policy remains active for these early
placements. Solvers and inventory were constructed before timing. No robot
motion or online execution was performed.

| Seed | CPU total, three searches | CUDA total, three searches | CPU selected objects | CUDA selected objects |
| --- | ---: | ---: | --- | --- |
| 0 | 15.42 s | 24.77 s | 43, 57, 1 | 43, 50, 7 |
| 1 | 19.36 s | 32.08 s | 44, 42, 1 | 44, 42, 2 |

All twelve selected placements passed the search's physical final validation
and had nonfailed states. Trees diverge as their accepted poses and proposals
change, so later steps are comparisons under equal budgets, not identical work.
The final overlap scores are not consistently better for either backend, and
two seeds cannot establish general quality equivalence. The CUDA seed-1 final
search took 15.81 s because already-running native work can exceed the soft limit.

A separate 15-second search starting from the recorded 22-stone state enables
the deeper-tree policy. **Neither backend selected a validated placement** within
that run: CPU took 15.67 s and CUDA 18.04 s. This is retained as a failed bounded
acceptance check, not omitted from the results or interpreted as successful
late-stage planning. The scene uses historical poses with current app profiles.

## Validation and remaining gates

- All 12 relevant core CUDA/posegen/Python CTest targets pass.
- All 77 targeted apps tests pass, including native CPU/CUDA MCTS smoke tests.
- Memcheck, racecheck, initcheck and synccheck report no errors on the expanded
  native suite. New cases exercise force limits 31, 32, 33, 64 and 65, mixed
  limits in one batch, batch-shape changes and graph reuse.
- Core and frozen app comparisons show no output regression from Graph replay
  or capacity changes. CPU/GPU numerical/feature differences remain visible.

The initial measurements identified CPU retry cost and iteration-limit and
contact/target transition differences as priorities. The follow-up below removes
CPU retries and measures the resulting candidate losses. The current
CUDA profile should be treated as experimental. These results do not support
claiming an end-to-end speedup, CPU parity, late-stage search success, or readiness
for hundreds of simultaneous GPU simulation rollouts.

Run commands and timing boundaries are documented in the
[benchmark README](../benchmarks/README.md#live-stacking-apps-continuation-and-search).

## GPU-only follow-up

The adapter now continues from finite accepted poses with either `iteration_limit`
or `precision_limit`, provided the inner force solve converged. A limited final
result still reports nonconvergence. Geometry/numerical failures, missing or
nonfinite results, overflow and unconverged force solves instead produce explicit
invalid results. Action generation rejects these even if convergence checking
or all optional filters are disabled. There are no CPU pose retries; physical
simulation and application filtering remain on CPU. Solver tolerances and
platform acceptance thresholds are unchanged.

The [GPU-only report](../benchmarks/results/cuda-posegen-gpu-only.json) retains
source identities, all timing samples, output hashes and acceptance differences.
The timed CUDA path asserts that no CPU pose solve executes. With capacity 128,
one warmup and three measured repetitions, the median replay measurements are:

| Frozen proposals | CPU, 12 workers | GPU with CPU retries | GPU only | Accepted: CPU / hybrid / GPU only |
| --- | ---: | ---: | ---: | ---: |
| Empty scene, 288 | 0.328 s | 1.881 s | 1.020 s | 288 / 288 / 286 |
| Recorded 22 stones, 128 | 1.402 s | 4.909 s | 3.018 s | 30 / 31 / 27 |

These acceptance counts **include application action filters**, and precede
physical simulation. GPU posegen produces usable results for 286/288 and 121/128,
respectively. All invalid results in these replays are geometry failures. All
119 empty-scene and 106 recorded-scene candidates that previously completed
without a CPU retry preserve their recorded outputs exactly. Repetitions are
deterministic. The policy change therefore improves replay time but loses some
candidates previously recovered by CPU; it does not establish CPU/GPU parity.

Under the same 15-second search budget, GPU-only seed 0 selects objects 43, 57,
and 7 in 21.86 seconds total. Seed 1 selects 44 and 42, then selects nothing in
its third search (15.81 seconds for that failed step). Five of six searches
therefore produce physically validated placements, versus six of six for both
previous CPU and hybrid runs. Validation occurs in the full root evaluations;
these early searches require no separate final-validation simulation. The
recorded22 search also selects nothing: pose generation consumes 16.34 seconds,
and no candidate reaches physical validation. Native work can overrun the soft
budget. Later search inputs diverge, so these are bounded search outcomes, not
paired numerical comparisons. The configured application budget is 240 seconds;
these checks intentionally use a tighter 15-second benchmark budget.

All 94 targeted adapter/action/schedule/excavator/tabletop tests pass, plus five
platform-feasibility parity tests. This follow-up changes no CUDA numerics.

## Why candidates are rejected

For the **same 128 recorded22 proposals**, the first rejection reasons are:

| Outcome | CPU | GPU only |
| --- | ---: | ---: |
| Accepted by action filters | 30 | 27 |
| Above the active layer | 80 | 77 |
| Excessive gap residual | 14 | 12 |
| Disconnected from the active layer | 3 | 3 |
| Final pose outside target | 1 | 2 |
| Geometry-query failure | 0 | 7 |

Thus the aggregate acceptance gap is 2.34 percentage points. Seven individual
proposals disagree: five CPU acceptances are lost and two are gained. Of the
seven GPU geometry failures, CPU accepts two and rejects five for other reasons.
The large overall rejection count is primarily shared application behavior.

The floor diagnostic reports active support height 0.79764 m and coverage
53.52%, below the 60% threshold for advancing a layer. Strict floor-first
filtering rejects candidate bottoms above support height + 0.20 m. Connectivity
requires at least one neighboring occupied grid cell when filling an occupied
layer. The pose objective does not encode these exact layer/grid rules, so a
converged static pose can still fail the application policy. This historical
scene is being evaluated under current profiles, not its original settings.

A diagnostic replay identifies all seven geometry failures as **target
Hausdorff direction solves**, not DSF contact-force failures. Their feature
status is `success` (finite evaluation), but six directions stall and one hits
50 iterations. Tangent residuals are 1.10e-6 to 1.67e-6 against the GPU's 1e-6
direction tolerance; implicit linear residuals are 3.57e-8 to 5.96e-8. This is
consistent with a near-tolerance FP32 stopping issue, rather than grossly invalid
geometry, but small stationarity residual alone does not certify derivative
accuracy. Direction-solver convergence needs a focused accuracy check before
changing acceptance or tolerances. All 35 terminal geometry failures in the
instrumented seed-1 search are also finite Hausdorff direction failures (32
stalled, three iteration-limited).

Physical rejection is a different stage. In the failed seed-1 third search,
520/576 proposals pass action filters, but all 24 shortlisted candidates fail
full physical validation. A diagnostic rerun reproduces this: nine fail
`target_motion_limit` and 15 fail `place_robustness`. All 15 robustness failures
include at least one noisy trial exceeding the motion limit; only two also
exceed the 0.15 m weighted displacement threshold. The profile uses four trials,
2 cm position noise (upward-only Z), and 5-degree rotation noise. The motion
limit is the accumulated normalized speed integral (including angular motion),
not net translation; simulation stops when it exceeds 0.20. Values just above
0.20 therefore reflect that stopping condition, not evidence of roundoff alone.

These failures also occur for fully converged poses, and CPU search already
rejects 69/84 physical evaluations across its six early searches. GPU-only
rejects 69/84 as well, but distributes its 15 successes across only five searches;
CPU distributes its 15 across all six. Static force equilibrium and gap checks
do not guarantee stability after release or under placement noise. CEM selects
12 poses using prior/height-map scores before these simulations, so a large
filtered pool does not guarantee that its shortlist contains a robust pose.
The identical aggregate physical success counts are not paired quality parity.

Priority is to resolve the near-tolerance GPU Hausdorff failures, then compare
CPU/GPU physical outcomes on identical shortlisted poses and examine how the
shortlist predicts robustness. Keep the physical thresholds unchanged while
doing this. For late-stage throughput, proposal generation/filtering and the
search time allocation also need attention. The diagnostic reruns and first-
failure counts are retained in the GPU-only report; final-tree summaries alone
omit retired retry candidates and undercount physical rejection reasons.

## Large-pool capacity scaling

The user accepted the previously measured candidate-yield tradeoff and requested
128/256/512-job capacity measurements. The throughput harness samples **512
distinct proposals** from the platform stream for each of the empty and
recorded22 scenes. These pools differ from the earlier 288/128-proposal replays.
Each capacity receives exactly the same pool and unmodified assets/profiles;
there is no input duplication or CPU pose retry. One warmup precedes three timed
runs. Setup, allocation, proposal sampling and simulation are excluded; pose
initialization, all four continuation stages, transfers and action filters are
included. These are independent solves on a fixed scene, not concurrent MCTS
trees. See the [recorded report](../benchmarks/results/cuda-posegen-throughput.json).

| Scene | GPU capacity | Full pool latency | Usable poses/s | Filter-accepted poses/s | Observed process VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Empty | 128 | 1.484 s | 340.3 | 340.3 | 872 MiB |
| Empty | 256 | 1.072 s | 471.3 | 471.3 | 1,596 MiB |
| Empty | 512 | 0.850 s | 594.2 | 594.2 | 3,048 MiB |
| Recorded22 | 128 | 11.518 s | 41.2 | 15.9 | 872 MiB |
| Recorded22 | 256 | 8.657 s | 54.8 | 21.1 | 1,596 MiB |
| Recorded22 | 512 | 7.261 s | 65.3 | 25.2 | 3,048 MiB |

All recorded candidate fields match exactly across capacities and repetitions,
including poses, costs, status sequences and filter decisions. GPU usable counts
are 505/512 empty and 474/512 recorded22; accepted counts are 505 and 183. The
512-job capacity improves throughput by **1.75x / 1.59x** over capacity 128,
with no observed capacity-induced quality change. The four continuation stages
require 16, eight, or four native calls at capacities 128, 256, or 512; submitted
stage sizes shrink when invalid candidates are removed. These actual sizes and
call latencies are retained in the report.

Workspace allocations are 726.9 / 1,453.9 / 2,907.8 MiB. Driver process snapshots
include additional context/model/graph allocations and show the figures above,
well within the 16 GB device for this workload. They are taken outside timing
and are not a sampled peak or whole-device usage. Capacity 512 is the best of
the three tested when 512 independent proposals are available. The application
adapter remains at 128 because its ordinary CEM round has 96 proposals; merely
allocating a larger workspace does not create a larger work pool.

The 12-worker CPU controls take **0.581 s / 5.339 s**, respectively, and accept
512 / 217 candidates. Thus the full GPU path at capacity 512 still takes
1.46x / 1.36x the CPU wall time. Native GPU calls take 0.530 s / 4.058 s;
approximately 0.320 s / 3.203 s remains outside them. In the dense case that is
44% of total time, nearly unchanged across capacities. This includes Python
initialization, problem/configuration construction, filtering and benchmark
recording; these measurements alone do not apportion the cost among those parts.
Native times include transfers and native preparation, so they are not pure
kernel timings and cannot be compared directly with threaded CPU timer sums.

The wider dense-scene pool reveals a **6.64 percentage-point acceptance gap**:
35.74% GPU versus 42.38% CPU. Fifty-two decisions disagree (43 losses, nine gains).
Of the 43 lost CPU acceptances, 24 fail GPU geometry queries, eight fail active-
layer height, seven fail layer connectivity, and four fail the gap threshold.
The 38 total GPU geometry failures include 14 proposals CPU also rejects for
other reasons. This larger-sample difference is distinct from the earlier
2.34-point result and is present at every GPU capacity; larger batching neither
causes nor resolves it. No physical-validation parity is claimed for this pool.

Next work should profile and reduce the time outside native GPU calls and
investigate the geometry failures while preserving GPU-only operation and
physical acceptance checks. Cross-node work aggregation can then use the larger
capacity when enough independent proposals exist. These measurements establish
useful batch scaling, but do not yet establish an application speedup over CPU.

## Host-side profiling

Profiling the same 512-proposal pools identifies **repeated fixed-scene geometry
work** as the largest host cost. The benchmark now supports nested phase timers
and a separate cProfile mode. No production solver, acceptance rule or cache
was changed. All recorded results in both profiling modes match the saved
capacity-512 baseline exactly, with zero CPU pose calls. The
[host-profile report](../benchmarks/results/cuda-posegen-host-profile.json)
retains all phase repetitions, call counts, source/binary identities and hashes.

These are exclusive wall times from the run at the median total elapsed time,
after one warmup and three measured phase-timing runs. Nested scene construction
is included in the problem-construction row once; native calls are excluded
from all host rows.

| Component | Empty scene | Recorded22 |
| --- | ---: | ---: |
| Height initialization | 0.058 s | 1.287 s |
| Active-floor filtering | 0.121 s | 0.908 s |
| Result conversion, diagnostics and candidate output | 0.070 s | 0.575 s |
| Problem and scene construction | 0.015 s | 0.275 s |
| Scheduled configuration | 0.024 s | 0.024 s |
| Other filters | 0.020 s | 0.012 s |
| Continuation bookkeeping and unattributed time | 0.020 s | 0.126 s |
| **Host work outside native calls** | **0.328 s** | **3.207 s** |
| Native calls, including preparation/transfers/waits | 0.546 s | 4.050 s |
| **Total** | **0.874 s** | **7.257 s** |

The original uninstrumented medians were 0.850 s and 7.261 s. Treat phase
measurements as attribution with timer overhead and normal run variation, not
new performance improvements. Separate cProfile runs take 1.275 s and 9.652 s;
their substantially higher overhead makes them useful for call paths/counts,
not absolute production timing. Cumulative cProfile rows overlap and must not
be added to the exclusive phase times above. The native 4.050 seconds is still
an opaque synchronous call boundary, not GPU-kernel-only time.

### Height initialization: unchanged stone bounds recomputed per proposal

`PlyHeightInitializer.initialize` runs 512 times. Each call transforms the
candidate PLY vertices and all 22 placed stones, then reduces each transformed
vertex array to minimum/maximum XYZ bounds. The call profile counts **11,776
transforms**, plus 11,776 minimum and 11,776 maximum reductions. Of these, 11,264
sets concern the unchanged placed stones; only 512 concern new candidates.
PLY vertices are already cached and there are no PLY reads in the warmed
profile. Repeated geometry transforms/reductions, rather than asset I/O, explain
the scene-size growth.

The first optimization should compute placed-stone world bounds once per input
state and reuse them across its proposals. Candidate bounds still depend on
each proposed orientation/position. Sharing must be limited to the actual input
snapshot (or an explicitly invalidated batch context), so different MCTS states
cannot accidentally reuse stale poses.

### Active-floor filtering: unchanged layer context rebuilt per candidate

After geometry and gap rejection, 438 candidates reach `ActiveFloorFilter`.
Each calls `context_details(state)`, rebuilding the same layer context. The
profile records **438 context builds**, **10,074 geometry entries** (438 times
22 placed stones plus one candidate), **6,132 mask evaluations** and **6,570 grid
constructions**. Repeated occupancy/layer calculations are visible in the call
tree; per-candidate floor checks themselves must still run.

The next optimization should share the input state's active-layer occupancy,
support height and neighbor mask, and reuse the policy's fixed sampling grid.
Only the new candidate geometry and its decision need evaluation per proposal.
Height initialization and floor filtering together account for **68.5% of the
dense scene's host time**. Some work in both phases is candidate-dependent, so
the combined 2.195 seconds is not a guaranteed removable cost.

### Result ownership and construction

Result conversion, diagnostics and candidate output consume another 0.575 s.
`_placement_result` materializes contact dictionaries; `PlacementSolveResult`
owns diagnostics through a deep copy. Limited-result replacement and
`_with_diagnostics` reconstruct results, repeating ownership copies. Accepted
actions and `ActionCandidate` also copy their diagnostics/actions. cProfile
records **4,081 top-level `deepcopy` calls and 1,160,310 entries including
recursive calls** across the dense run. Those calls overlap several phases;
their instrumented time is not a separate additive cost.

After shared-scene preparation, reduce redundant diagnostics materialization
and ownership copies while preserving the existing immutability/isolation
contract. Problem construction costs 0.275 s and configuration only 0.024 s,
so moving the entire continuation schedule onto the GPU is a lower priority
for the measured host bottleneck. It may still help transfer and synchronization
costs inside native calls, which this profile does not resolve.

## Implemented batch-local scene reuse

The first two host optimizations are implemented in stacking-apps and measured
sequentially. `PlyHeightInitializer.prepare_scene` computes each placed stone's
world bounds once per input state. `ActiveFloorFilter.prepare_scene` computes
the active-layer context once per input state that reaches that filter. Candidate
checks reuse its occupancy, support height, neighbor mask and sampling grid.
Candidate geometry, footprint padding, support ordering, tolerances and filter
decisions retain the same computations.

The batch coordinator owns a local context dictionary keyed by service and
state identity. Jobs retain the input states for the entire call; they must
remain read-only during it. Contexts are created lazily after initial validity
checks and are discarded on return or exception. Different states have separate
contexts, and modifying a State between calls causes fresh preparation even
when its Python identity is unchanged. There is no persistent scene cache in a
solver or policy. Collaborators without the optional preparation hook keep their
existing interface, and scalar CPU initialization still prepares each call.
The common floor check also uses the grid/neighbor mask already present in its
context, benefiting scalar callers without retaining mutable shared state.

The [scene-reuse report](../benchmarks/results/cuda-posegen-scene-reuse.json)
preserves intermediate and final measurements. At capacity 512, the recorded22
phase-timed runs give the following breakdown (one warmup, three measured runs;
times from the run at median total latency):

| Component | Before | Bounds reuse only | Bounds and floor reuse |
| --- | ---: | ---: | ---: |
| Height initialization | 1.287 s | 0.113 s | 0.112 s |
| Active-floor filtering | 0.908 s | 0.905 s | 0.071 s |
| All work outside native calls | 3.207 s | 2.035 s | 1.188 s |
| Native calls | 4.049 s | 4.046 s | 4.040 s |
| **Full pool latency** | **7.257 s** | **6.081 s** | **5.229 s** |

This reduces host time by **63%**. The phase timers charge one-time filter
preparation to the surrounding candidate-output phase, so the floor row excludes
that single context build; total host and full-pool times include it. Bounds
reuse leaves the empty-scene phase time essentially unchanged (0.874 s before,
0.878 s after bounds), as expected when there are no placed stones to prepare.
Adding floor reuse reduces it to 0.831 s.

Separate final runs without phase instrumentation and fresh CPU controls give:

| Same 512-proposal pool | Original GPU | Optimized GPU | CPU, 12 workers, fresh control |
| --- | ---: | ---: | ---: |
| Empty | 0.850 s | 0.821 s | 0.545 s |
| Recorded22 | 7.261 s | 5.238 s | 5.295 s |

The dense GPU path is **28% lower latency / 1.39x throughput** than its original
version and now approximately matches CPU wall time. Its measured 1.1% advantage
over this CPU control is too small to claim a robust speedup from three samples.
CPU remains faster on the empty workload. Dense accepted-candidate throughput
is 34.94/s GPU versus 40.98/s CPU because their pre-existing acceptance counts
remain 183 versus 217; equal wall time does not imply equal accepted throughput.
Observed GPU process memory remains 3,048 MiB, including the unchanged workspace.

Every recorded pose, cost, status sequence and acceptance/rejection decision is
identical to its own CPU or GPU baseline, across all warmups and measured runs.
CUDA makes zero CPU pose calls. All **129 targeted apps tests pass**, including
new checks for interleaved states, ordered equal-height supports, changed poses
between batches, failed-batch cleanup and both floor coverage modes. Existing
native CPU/CUDA planning and platform floor tests also pass. No CUDA kernel or
solver arithmetic changed. The remaining approximately 1.19 seconds outside
native calls still includes result/diagnostic ownership copies; that work is a
separate follow-up, with the existing isolation contract preserved here.

## Capacity scaling beyond 512

The [2,048-proposal report](../benchmarks/results/cuda-posegen-large-batch.json)
compares GPU capacities 512, 1,024 and 2,048 with the current 12-worker CPU path
on the RTX 5060 Ti 16 GB. Every configuration processes the same **2,048 distinct
placement problems per scene**, with one warmup and three timed repetitions in
sequential processes. Each problem optimizes one candidate stone against the
same empty or recorded22 base scene; these are not 2,048 independent MCTS trees
or whole-stack pose optimizations.

The normal sampler caps each available object at 32 proposals, so this experiment
raises that benchmark-only count to 42 for the 49-object empty inventory and 76
for the 27 objects remaining in recorded22. It takes the first 2,048 entries of
the resulting interleaved stream and verifies uniqueness. Geometry, sharpness,
tolerances, continuation and filters are unchanged. These larger pools have
different sampling from the earlier 512-proposal measurements; compare the rows
below with each other, not their acceptance fractions with the older pool.

Median full-pool elapsed time includes initialization, four-stage continuation,
transfers, result conversion and action filters. Setup/allocation, sampling,
JSON export, memory queries and physical simulation are outside timing.

| Backend / capacity | Empty | Recorded22 | Observed process VRAM |
| --- | ---: | ---: | ---: |
| GPU / 512 | 3.471 s | 21.200 s | 3,048 MiB |
| GPU / 1,024 | 3.029 s | **20.270 s** | 5,956 MiB |
| GPU / 2,048 | **2.875 s** | 23.525 s | 11,774 MiB |
| CPU / 12 workers | **2.382 s** | 20.670 s | — |

These are process-memory snapshots after runs, not sampled peaks; context,
models and graphs are included. The padded workspace alone reserves 2,907.77,
5,815.54 and 11,631.09 MiB respectively. Capacity 2,048 fits on this 16 GB card.

On recorded22, doubling capacity from 512 to 1,024 reduces elapsed time by only
4.4%; doubling again increases it by 16.1%. The best measured GPU result is
only 1.02x the CPU throughput, too small an advantage to establish a robust
speedup from three samples. On the empty scene capacity 2,048 reduces latency
by 17.2% relative to 512, but remains slower than the CPU control.

| Recorded22 capacity | Native calls | Native wall time | Time outside native calls |
| --- | ---: | ---: | ---: |
| 512 | 16 | 16.203 s | 4.997 s |
| 1,024 | 8 | 15.212 s | 5.058 s |
| 2,048 | 4 | 18.457 s | 5.068 s |

Times in this breakdown come from each configuration's median-total run.
Native wall time includes native preparation and transfers, not just kernels.
Capacity reduces the number of submissions but does not remove per-candidate
host work. The regression at 2,048 occurs inside native calls. Current force
sweeps launch grids over the submitted batch and padded body/contact capacities,
and batch-wide progress checks continue until the remaining active work ends.
Larger grids, memory traffic/cache behavior and long-running candidates are
profiling targets; this timing experiment does not distinguish their costs or
prove an occupancy, bandwidth or register-spill bottleneck.

Every GPU candidate record is **exactly identical across all three capacities
and all repetitions**, including poses, costs, stage statuses, validity and
acceptance decisions. CUDA makes zero CPU pose calls. Recorded22 yields 1,877
usable GPU results and 875 filter survivors, versus 2,048 usable CPU results and
1,027 survivors. At capacity 1,024 this is 43.17 accepted candidates/s versus
49.68/s for CPU. The empty pool yields 2,014 GPU survivors versus 2,048 CPU.
All 171 dense and 34 empty invalid GPU results report geometry failure.
Filter survival does not include subsequent physical validation.

For this implementation, 512–1,024 is the measured useful capacity range for
the dense workload. Increasing capacity to 2,048 consumes roughly twice the
VRAM of 1,024 and slows it down. Keep the production capacity unchanged until
native profiling explains the scaling behavior; a larger candidate pool can
still be processed in successive chunks. The benchmark extension also retains
the prior 512-proposal sampling behavior when no increase is needed.

## Native scalability profiling

The [native profile report](../benchmarks/results/cuda-posegen-native-profile.json)
records Nsight Systems 2025.3.2 traces of the same 2,048 recorded22 problems at
capacities 512, 1,024 and 2,048. Each process runs one untraced warmup followed by
one traced repeat, with CUDA graph **node** tracing enabled and CPU sampling
disabled. `--cuda-profile` brackets only that measured repeat with CUDA profiler
APIs. Every exposed GPU result matches the unprofiled baseline exactly, with
zero CPU pose calls. No production kernel, capacity or numerical setting changes
were made for tracing.

The main scalability problem is the force ADMM path, especially the body-update
kernel. Summed device kernel durations are:

| GPU kernel group | Capacity 512 | Capacity 1,024 | Capacity 2,048 |
| --- | ---: | ---: | ---: |
| Force sweeps: prepare, bodies, project, reduce | 12.284 s | 12.494 s | **16.210 s** |
| Body update alone, included above | 3.230 s | 4.206 s | **7.448 s** |
| Queued support/contact/Hausdorff queries | 1.592 s | 1.351 s | 1.208 s |
| Query generation | 0.666 s | 0.343 s | 0.178 s |
| Force graph assembly | 0.827 s | 0.650 s | 0.568 s |
| Other kernels | 0.237 s | 0.205 s | 0.200 s |
| Force-sweep share of kernel time | 78.7% | 83.1% | **88.3%** |

These traced totals are diagnostic, not replacements for the unprofiled median
throughput figures. Traced full-pipeline elapsed times are 21.84 / 20.85 / 23.92
seconds, versus prior unprofiled medians of 21.20 / 20.27 / 23.53 seconds. Host
work outside native calls is still approximately five seconds in every trace.

### Launching less often does not mean less scheduled work

The `bodies` kernel executes 319,144 / 175,240 / 94,568 times, respectively,
including nodes replayed inside CUDA Graphs. Its total launched block count
**increases** from 1.221 billion to 1.341 billion to 1.447 billion. Each launch
still covers eight groups of four body warps per scene, regardless of which
scenes or bodies have finished. The force kernels check status and actual
counts after launch, so these are scheduled blocks, not a count of useful
updates. Larger batches couple more scenes to the batch-wide progress cadence
and retain larger grids while the remaining active scenes finish.

From 1,024 to 2,048, scheduled body blocks rise about 7.9%, but body-kernel time
rises 77.1%. Extra blocks alone do not explain the regression. Working-set size,
memory access layout and the distribution of active work need controlled
experiments. In particular, body updates repeatedly access incidence Jacobians,
right-hand sides and forces through an array of incidence structs. The trace
does not measure cache misses, bandwidth or the useful-work fraction of blocks.

`bodies` includes matrix setup/factorization when dirty, the auxiliary solve,
force reconstruction and residual reductions. Its 7.45-second total does **not**
establish that recovering force from the Woodbury auxiliary variable is itself
the bottleneck. The force kernels report 34–40 registers per thread and zero
local-memory bytes per thread in trace metadata. Hardware performance counters
remain restricted (`RmProfilingAdminOnly=1`); this is not a measured spill-traffic
or occupancy result.

### Transfers and synchronization

Actual H2D plus D2H device-copy durations are only **24.46 / 22.25 / 20.65 ms**.
The reports also show 16.17 / 15.43 / 18.59 seconds in the host
`cudaMemcpyAsync` API, overwhelmingly associated with the **four-byte progress
readback**: 11,805 / 6,392 / 3,413 calls. `Buffer::download` uses a host vector
and immediately synchronizes; in these traces the preceding GPU work is waited
on mainly inside the copy API. That time overlaps kernel execution and must
not be counted again as transfer bandwidth cost or independent CPU computation.

The force-graph launch API accounts for 0.511 / 0.284 / 0.155 seconds. Graph
instantiation costs just 3.47 / 1.83 / 0.99 ms. Fewer launches already help,
but neither graph rebuilding nor PCIe copying explains the 2,048 regression.
An asynchronous progress mechanism may reduce gaps, but cannot remove the
underlying kernel work merely by moving where the host waits.

### Controlled contact-padding experiment

A separate, unprofiled capacity-2,048 experiment changes only the contact cap
from 512 to 128, keeping the Small preset's other limits, configurations and
inputs. The four timed/warmup runs preserve every recorded output and introduce
no overflow failures. Median time is **23.244 s**, versus the prior 23.525 s;
observed process VRAM drops from 11,774 to 11,130 MiB. This roughly 1.2% latency
difference is too small to establish a substantial improvement from three
samples. Reducing contact padding alone does not solve the scaling problem.
The wrapper source and exact comparisons are retained in the report. The
smaller limit is an experiment for this pool, not a safe production maximum.

### Next optimization targets

1. Compact active force scenes/bodies at the existing progress boundaries,
   retaining per-scene state and status guards inside each 32-sweep replay.
   Measure whether eliminating inactive and padded blocks pays for compaction.
2. Profile and improve the body-update memory accesses. Compare layouts or
   cached per-incidence quantities before changing the Woodbury arithmetic;
   preserve operation order where possible and compare every recorded result.
3. Revisit device-side iteration/fusion only after those measurements. Keeping
   state near the computation could reduce repeated global-memory traffic,
   but register/shared-memory usage and cross-body consensus make this a larger
   change with its own occupancy and correctness checks.

Collision-query optimization and smaller transfer buffers are lower priorities
for this particular dense-workload regression. Continue testing capacities 512,
1,024 and 2,048; a speedup in one small batch does not establish scalability.

## Active-force scene compaction

Posegen now compacts unfinished force scenes during its existing progress
checks. A stable tiled CUB block scan writes scene indices in their original
order, along with the active count and pose-progress flags. The host reads two
words instead of one at the same synchronization points; there is no additional
readback. Force state and result indexing stay in their original scene slots.

The next group of 32 sweeps uses that list when its rounded grid is smaller
than the submitted batch; otherwise it retains direct indexing. This avoids
paying for indirection when it would remove no scheduled blocks. Compacted CUDA
Graphs are cached for power-of-two grid sizes, so the scene dimension shrinks
with the active count without recapturing at every change. A separate direct
graph is replaced when the submitted batch size changes. The final compacted
bucket is capped at CUDA's 65,535 grid-y limit. Queued kernels check the active count
before indexing the list, then retains its original per-scene convergence guard.
Scenes finishing within a group therefore stop updating immediately and leave
the list at the next check. The direct tail for iteration limits not divisible
by 32 uses the same list. Graphs can be reused across different input batch sizes
because queued sweeps use the current device count and indices, not the batch
size from capture time.

The standalone force solver still uses the direct-index specialization. Final
force/result assembly also retains direct scene indexing. Body/contact padding,
ADMM arithmetic, penalty updates, convergence checks, continuation and public
configuration are unchanged. Added device storage is one unsigned index per
workspace scene plus one extra progress word; cached graph metadata adds some
driver memory. This change compacts scenes, not individual bodies or contacts.

The regression test now mixes 129 scenes with limits 1, 31, 32, 33, 64, 65 and
97. It checks exact objectives, gradients, Hessians and force iteration counts
against single-scene solves, then reverses the inputs, reuses a partial batch
and grows it again. This exercises multiple scan tiles, rounded graph buckets,
stale list entries, and scenes completing at different points within a replay.

The [compaction report](../benchmarks/results/cuda-posegen-force-compaction.json)
retains all final repetitions, exact-output comparisons, memory observations
and the preliminary scheduling trials. On the same 2,048-proposal pools, one
warmup and three measured repetitions per configuration give:

| Scene | Capacity | Before | Compacted | Latency change |
| --- | ---: | ---: | ---: | ---: |
| Empty | 512 | 3.471 s | 3.240 s | 6.7% lower |
| Empty | 1,024 | 3.029 s | 2.638 s | 12.9% lower |
| Empty | 2,048 | 2.875 s | 2.294 s | **20.2% lower** |
| Recorded22 | 512 | 21.200 s | 21.415 s | 1.0% higher |
| Recorded22 | 1,024 | 20.270 s | 20.077 s | 0.9% lower |
| Recorded22 | 2,048 | 23.525 s | 22.935 s | 2.5% lower |

The dense results are close to baseline, including a small measured regression
at 512. This is useful for lighter problems and batches with completed scenes,
but does not resolve the dense force-body scaling bottleneck. Do not infer a
robust speedup from the approximately 1% dense changes. At 2,048, empty-pool
throughput improves 1.25x; recorded22 still runs faster at capacity 1,024.
Production workspace capacity remains unchanged.

All six configurations preserve every recorded pose, cost, status sequence and
acceptance/rejection decision across all warmups and timed runs, with zero CPU
pose calls. The accepted counts remain 2,014 empty and 875 recorded22. Process
VRAM snapshots are 3,050 / 5,958 / 11,776 MiB, about 2 MiB above their baselines.
Compiled force kernels retain their previous 34–40 registers per thread with
zero stack and local-memory bytes; the new progress scan uses 24 registers and
also has zero stack/local-memory bytes. These resource checks do not substitute
for hardware bandwidth/cache counters.

A final capacity-2,048 Nsight trace confirms that scheduled body blocks fall
from **1,447,445,760 to 181,977,408 (87.4% fewer)**, while the number of body
kernel executions remains 94,568. Body-kernel time falls from 7.448 to 6.696
seconds; all force-sweep kernels together fall from 16.210 to 15.314 seconds.
The stable scan itself takes 34.5 ms across the 3,413 progress checks. These
traced kernel figures are diagnostic and should not be substituted for the
unprofiled medians above.

Of those body executions, only 6,048 use the full direct grid, but they consume
5.572 of the 6.696 seconds. The remaining 88,520 compacted executions consume
1.125 seconds. Most remaining cost is therefore in the relatively few sweeps
with many active scenes, rather than scheduling the completed-scene tail.
Body-update memory access and computation remain the next dense-workload target.

Validation passes for the native force and posegen targets and Python CUDA
posegen bindings. Compute Sanitizer memcheck, racecheck, initcheck and synccheck
all pass the full native posegen regression suite, including the expanded
129-scene compaction test; racecheck reports zero errors and zero warnings.
The final trace also matches the original candidate records exactly.

## Force-sweep data reuse

The next optimization removes repeated reads and calculations inside each force
solve. The body kernel now accumulates all six auxiliary RHS components in one
traversal of each lane's force coordinates, reusing coordinate indices, inverse
diagonal values and RHS values. Multiplication order, per-component accumulation
order and warp reductions stay unchanged.

Force preparation also reuses its gravity/wrench linear term, `q`, after the
first sweep. Geometry Jacobians, wrench weights, normalized mass, gravity and
boundary status are fixed throughout an inner force solve; ADMM penalty updates
change the diagonal inverse but do not change `q`. Every new force job resets
its iteration count, so the first sweep refreshes `q` for new poses, continuation
stages, changed inputs and reused workspace slots. The existing incidence field
stores it; no additional buffer, capacity or public configuration is introduced.

A separate inverse-weighted Jacobian cache was tested and removed. Its initial
dense capacity-2,048 run took 23.79 seconds and used 144 MiB more VRAM. The
single-traversal-only trial took 22.61 seconds; invariant-term reuse alone took
20.82 seconds. These were single measured repeats used to choose the next
experiment, not final throughput estimates. All trial outputs matched the
recorded reference.

Final measurements use the same two pools of 2,048 distinct placement problems,
one warmup and three timed repetitions per configuration. A saved pre-change
native binary was rerun for a fresh dense capacity-2,048 control; its binary hash
matches the preceding force-compaction build. Other capacities use the saved
compaction results. The [force-reuse report](../benchmarks/results/cuda-posegen-force-reuse.json)
retains timing samples, binary identities, output hashes, trial results and the
fresh control.

| Scene (2,048 proposals) | Batch capacity | Before (s) | After (s) | Latency reduction |
| --- | ---: | ---: | ---: | ---: |
| Recorded22 | 512 | 21.415 | 19.923 | 7.0% |
| Recorded22 | 1,024 | 20.077 | 18.263 | 9.0% |
| Recorded22 | 2,048 | 22.930 | 20.614 | 10.1% |
| Empty | 512 | 3.240 | 3.108 | 4.1% |
| Empty | 1,024 | 2.638 | 2.533 | 4.0% |
| Empty | 2,048 | 2.294 | 2.248 | 2.0% |

All recorded poses, gap/equilibrium residuals, stage statuses and action-filter
outcomes match the preceding GPU reference exactly, including warmup and all
three measured repeats. CPU pose solves and retries remain zero. Recorded22
still produces 1,877 usable results and 875 accepted candidates; the empty pool
produces 2,014 usable/accepted candidates. Process VRAM observations remain
3,050 / 5,958 / 11,776 MiB at the three capacities, respectively.

Capacity 1,024 remains fastest for the dense pool. Its 18.26-second median is
below the earlier 12-worker CPU result of 20.67 seconds, but CPU accepted 1,027
candidates versus GPU's 875. This comparison does not establish equal quality or
an MCTS speedup; physical simulation is outside this timing.

A separate dense capacity-2,048 Nsight Systems trace attributes the change:

| Device kernel group | Before (s) | After (s) |
| --- | ---: | ---: |
| Force preparation | 4.077 | 2.244 |
| Body updates | 6.696 | 6.267 |
| All force sweeps | 15.314 | 13.028 |

The body grid schedules the same 181,977,408 blocks in both traces; this change
reduces work within kernels. Most of the observed kernel-time saving is in
preparation. These single traced runs diagnose attribution, not the unprofiled
latency medians above. Body updates still consume about 41% of total kernel time.
Hardware counters remain restricted, so the trace does not prove a particular
cache, bandwidth or occupancy limit.

Compiled resource usage for both direct and queued variants reports 32 registers
per preparation thread (previously 34) and 40 per body-update thread (unchanged),
with zero stack and local-memory bytes. The extra six-component accumulator does
not introduce compiled register spilling on this sm_120 build.

The three selected CTest targets (`cuda-force`, `cuda-posegen`, and
`cuda-posegen-bindings`) pass. A new force regression changes gravity, wrench
weights, mass, boundary status and the Jacobian while reusing a solver slot,
compares with the CPU reference, then restores the original inputs and requires
exact restoration of GPU force state. Existing tests cover penalty updates,
warm starts, mixed iteration limits and partial/reordered scene batches.

Compute Sanitizer memcheck, racecheck, initcheck and synccheck all pass on both
the full native posegen suite and the standalone force suite: zero errors,
and zero race hazards or warnings. The report retains their log hashes and
summaries alongside compiled resource usage and kernel trace measurements.

## Incidence layout and fused force tails

The next three experiments were run in order, with the preceding GPU outputs
as the reference. The cooperative 6×6 triangular solve preserved subtraction
order and exact outputs but did not improve the dense capacity-1,024 pipeline:
18.31 seconds versus 18.23 seconds for a fresh pre-change binary control (three
measured repeats each). It was removed; the existing substitution remains.

The retained layout change stores incidence fields in tiles of 32 incidences.
Adjacent incidences now place the same Jacobian, force, dual or RHS component
next to each other. This replaces the original incidence buffer rather than
adding a cache. A lightweight indexed view keeps scene/body offsets unchanged;
ordinary AoS values remain for infrequent warm-state snapshots. Default
capacities allocate the same number of bytes. Non-aligned capacities round the
total allocation up to one final tile, adding at most 31 incidence slots;
scene boundaries need not align with tiles.

An isolated layout-only run takes 14.23 seconds at dense capacity 1,024, versus
18.23 seconds for the fresh control. No force arithmetic, penalties, tolerances,
contact ordering or stopping criteria change. This is evidence for the layout
change as a whole; restricted hardware counters still prevent attributing it
to a particular cache or bandwidth limit.

The third experiment fuses force sweeps when at most 64 scenes remain active.
One 256-thread block owns each scene and performs preparation, body updates,
contact projection and residual reduction, separated by block barriers. Eight
warps traverse bodies; threads traverse contacts. Work beyond those counts is
strided, so fusion introduces no smaller body/contact capacity. The block runs
up to the existing 32-sweep progress boundary, checking the scene's completion
status after each sweep. Larger active batches retain cached CUDA Graphs and
the separate kernels. Short final groups preserve their exact iteration budget.

The first 128-thread fused variant took 14.35 seconds in a one-repeat trial and
was rejected. The 256-thread variant took 13.58 seconds in its first trial;
final multi-repeat measurements follow below. The separate and fused kernels
share the same device phase functions, including each warp's reduction order.

The [layout/fusion report](../benchmarks/results/cuda-posegen-force-layout-tail.json)
retains the fresh control, accepted and rejected experiments, final timing
samples, binary identities, output hashes and validation evidence. An
intermediate layout run that overlapped a build is excluded. Each final
configuration uses one warmup and three isolated measured repeats on the same
2,048-proposal pools, with the same timing boundaries as the preceding sections.

| Scene (2,048 proposals) | Batch capacity | Before (s) | After (s) | Latency reduction |
| --- | ---: | ---: | ---: | ---: |
| Recorded22 | 512 | 19.923 | 16.264 | 18.4% |
| Recorded22 | 1,024 | 18.226 | 13.596 | 25.4% |
| Recorded22 | 2,048 | 20.614 | 12.725 | 38.3% |
| Empty | 512 | 3.108 | 2.754 | 11.4% |
| Empty | 1,024 | 2.533 | 2.363 | 6.7% |
| Empty | 2,048 | 2.248 | 2.126 | 5.4% |

Only dense capacity 1,024 uses the fresh archived-binary baseline; the other
rows use the preceding force-reuse results. Capacity 2,048 is now fastest in
both pools. The dense pool's 12.72-second result reverses the previous slowdown
at this capacity. This remains a pose-generation pipeline measurement; physical
simulation and full MCTS search are outside these timings.

All recorded poses, gap/equilibrium residuals, stage statuses and filter outcomes
match the preceding GPU reference exactly in every warmup and timed repetition.
Recorded22 still produces 1,877 usable results and 875 accepted candidates; the
empty pool produces 2,014 usable/accepted candidates. CPU pose calls and retries
remain zero. Default workspace bytes are identical; process VRAM snapshots are
3,048 / 5,956 / 11,774 MiB at capacities 512 / 1,024 / 2,048, respectively. These observations are slightly
below the preceding build; small active batches no longer need cached graph
variants.

The final dense capacity-2,048 trace reports 5.027 seconds in force kernels,
down from 13.028 seconds in the preceding build. The count of force-kernel
executions falls from 378,272 to 124,629, including 2,005 fused-tail executions.
Total device kernel time is 7.201 seconds. Separate direct body kernels fall
from 5.286 to 0.952 seconds over the same 6,048 executions; queued body timing
also changes which sweeps it covers because small scenes now run in the fused
kernel. Do not compare queued kernel categories alone as identical work.
These are single traced runs; the table above uses unprofiled medians.

Compiled resource usage reports 40 registers per body-update or fused-tail
thread, with zero stack/local-memory bytes. The tail block has 1,536 bytes of
explicit matrix scratch (the binary resource report lists 2,560 shared bytes).
Preparation uses 33 registers and projection uses 38. No compiled register
spilling is introduced by the layout or fusion on this sm_120 build.

Validation includes the three selected CTest targets (`cuda-force`,
`cuda-posegen`, and `cuda-posegen-bindings`). The force regression compares every
stored bit between separate kernels and fused sweeps after groups of
1 / 31 / 32 / 1 / 32 sweeps, with shrinking/reordered active scene IDs, mixed
iteration limits, 11 body slots (including empty bodies), 269 contacts and
non-aligned incidence strides. This exercises both body and contact work beyond
the eight warps / 256 threads of one block. A separate tiled-slot regression
checks shared and partial tiles against individually solved jobs. Posegen
regressions cover the 64/65-scene dispatch boundary, 129 mixed iteration limits,
partial/reordered batches and workspace reuse.

Compute Sanitizer memcheck, racecheck, initcheck and synccheck pass on both the
full native posegen suite and the strengthened standalone force suite, with
zero errors and zero race hazards/warnings. The report records the final log
hashes and summaries. No CPU solver or retry policy changes are included.

## Refreshed host profile and contact tiling

After incidence tiling and fused force tails, a fresh dense capacity-2,048
control takes 12.357 seconds (one warmup and three timed repeats), with exact
matches to the preceding GPU outputs. The phase-instrumented median is 12.416
seconds. Median exclusive phase times are:

| Phase | Calls per repeat | Seconds |
| --- | ---: | ---: |
| Native CUDA calls (including packing/transfers/waits) | 4 | 7.313 |
| Problem construction, excluding scene builder | 7,805 | 0.933 |
| Scene construction | 7,805 | 0.171 |
| Result conversion | 1,877 | 1.091 |
| Result diagnostics | 2,048 | 0.444 |
| Candidate output, excluding filters | 2,048 | 1.039 |
| Initialization | 2,048 | 0.444 |
| Continuation bookkeeping, excluding nested phases | 1 | 0.413 |
| Scheduled configuration | 7,805 | 0.095 |
| All filters | — | 0.339 |

Phase medians are calculated separately and need not sum exactly to the median
pipeline time. The native-call time includes device work; it is not host
scheduling overhead. In particular, progress-flag waits happen inside native
calls and do not explain the roughly five seconds outside those calls.

A separate cProfile run identifies repeated diagnostic ownership copies:
4,974,260 recursive `deepcopy` calls (16,989 top-level calls), including 3,178,767
NumPy array copies. The call paths include `_placement_result`,
`_with_diagnostics`, and construction of `Action` / `ActionCandidate` in
`_finish_candidate`. In stacking-apps, `_owned` deep-copies diagnostic mappings,
and dataclass replacements construct another owned result. The problem path
also constructs 179,515 `SceneObjectInstance` records over four stages.

The cProfile run takes 20.655 seconds because instrumentation is expensive.
Its cumulative times overlap and must not be interpreted as removable time or
added together. The counts and call paths identify repeated copying; the phase
measurements establish its surrounding cost. Consolidating result/diagnostic
construction while preserving independent ownership is the next host-side
experiment. This change does not modify stacking-apps ownership semantics or
omit diagnostics.

The core optimization tested next transposes force-contact fields within
32-contact tiles. Neighboring contact lanes access adjacent indices, friction,
representative-force components and residual fields. The new buffer replaces
the old contact buffer; incidence storage and the 64-scene fused-tail policy
are unchanged. Graph assembly, force solving and objective/output collection
use the same indexed view. Default workspace bytes are identical; arbitrary
capacities may add up to 31 contact slots in the final allocation tile. Other
per-contact buffers retain their original capacity, independent of tile count.

The [contact-layout report](../benchmarks/results/cuda-posegen-contact-layout.json)
retains the fresh control, both host profiles, cProfile call rows, final timing
samples, binary identities, output hashes and native validation evidence.
Final capacity comparisons use one warmup and three timed repeats per case.
Only dense capacity 2,048 uses the fresh baseline; other rows compare with the
preceding incidence-layout/fused-tail report. All use the same fixed pools of
2,048 distinct placement proposals and exclude physical simulation.

| Scene (2,048 proposals) | Batch capacity | Before (s) | After (s) | Latency reduction |
| --- | ---: | ---: | ---: | ---: |
| Recorded22 | 512 | 16.264 | 14.449 | 11.2% |
| Recorded22 | 1,024 | 13.596 | 11.948 | 12.1% |
| Recorded22 | 2,048 | 12.357 | 11.015 | 10.9% |
| Empty | 512 | 2.754 | 2.720 | 1.3% |
| Empty | 1,024 | 2.363 | 2.301 | 2.6% |
| Empty | 2,048 | 2.126 | 2.110 | 0.8% |

The dense improvement is consistent across capacities. Empty-scene differences
are small and should be treated as roughly unchanged performance rather than
strong evidence of a speedup. Capacity 2,048 remains fastest for both pools.
Recorded GPU poses, residuals, stage statuses and filter outcomes match exactly
in all warmup and measured repetitions. Counts remain 1,877 usable / 875
accepted for recorded22 and 2,014 usable/accepted for empty, with zero CPU pose
calls or retries. Default workspace bytes and process VRAM observations remain
unchanged at 3,048 / 5,956 / 11,774 MiB across the three capacities.

The final dense capacity-2,048 trace keeps the same 30,656 executions of each
separate force phase and 2,005 fused-tail executions. It attributes most of the
gain to contact projection:

| Device kernel group | Before (s) | After (s) |
| --- | ---: | ---: |
| Separate projection | 2.019 | 0.735 |
| Separate preparation | 0.567 | 0.438 |
| Separate body updates | 1.572 | 1.517 |
| Fused tails | 0.757 | 0.731 |
| All force kernels | 5.027 | 3.520 |

Total device kernel time falls from 7.201 to 5.643 seconds. These single traced
runs explain attribution; the table above remains the unprofiled latency
comparison. No claim about a specific hardware cache or occupancy limit is made
without the restricted performance counters.

Compiled resource usage reports 38 registers per projection thread and 40 for
body updates and fused tails, unchanged from the preceding build. Reduction
uses 40 instead of 38; all force kernels still report zero stack/local-memory
bytes. The new contact view introduces no compiled register spilling on sm_120.

The selected CTest targets pass (`cuda-force`, `cuda-posegen`, and
`cuda-posegen-bindings`). The non-aligned-slot test now uses seven scenes so both
contact and incidence storage cross tile boundaries and end with partial tiles;
reordered and individual solves match exactly. Existing CPU-reference checks,
269-contact fused/separate bitwise state comparisons, 64/65-scene dispatch,
warm starts, penalty updates and overflow/failure cases remain covered.

Compute Sanitizer memcheck, racecheck, initcheck and synccheck pass on both the
full posegen and standalone force suites, with zero errors and zero race
hazards/warnings. Final log hashes and summaries are retained in the report.
No CPU solver, continuation schedule, retry policy or stacking-apps production
code changed in this experiment.

## Mixed MCTS frontiers and larger proposal populations

The current CUDA solver handles actual heterogeneous MCTS requests correctly,
but the application often supplies too few proposals per call to benefit from a
large workspace. The [frontier report](../benchmarks/results/cuda-mcts-frontier.json)
separates unchanged-input replay from live search with a larger proposal budget.
All experiments ran sequentially on the RTX 5060 Ti. Neither production solver
code nor stacking-apps production settings changed during this validation.

The historical recorded22 root did not produce a usable descendant frontier:
CPU and CUDA each physically rejected all 48 root candidates across the initial
round and three retry rounds. Their elapsed times were 29.526 and 39.116 seconds,
respectively, under a 60-second limit. Both produced proposals that passed action
filters, but later validation rejected motion. The first eight recorded poses
also failed this screen. These are useful dense posegen workloads, but passing
posegen filters does not establish a valid live-search root under current
simulation settings.

A fresh CUDA-posegen / CPU-simulation sequence from empty instead produced eight
physically accepted placements with the default early-depth policy. Its root is
preserved as [excavator-mcts8.json](../benchmarks/scenes/excavator-mcts8.json).
The application limits early searches to depth one until eight stones are
placed. Deeper search then produced genuine mixed-node placement submissions.
The preserved root contains geometry, not trajectory history or a resumable tree.

### Fixed mixed-frontier replay

The [corpus](../benchmarks/scenes/excavator-mcts-frontier.json.gz) contains 287
proposal attempts from 22 actual mixed submissions and 22 distinct parent
scenes, with nine or ten placed stones. There are 273 distinct scene/object/pose
inputs; repeated attempts are retained because they were part of the actual
workload. Submissions contain 2–29 proposals, spanning up to eight parent scenes.
Scene identities include all parent poses, so branches with identical body IDs
remain distinguishable. Diagnostic arrays retain their NumPy types and dtypes;
converting them to Python lists would distort host-copy timing.

Replay includes initialization, all continuation stages, result conversion and
action filters. It excludes proposal sampling and physical simulation. Each row
uses one warmup and three timed repeats; setup and workspace allocation are
outside timing. `Submitted` retains all 22 original submission boundaries.
`Pooled` combines the recorded jobs offline, including jobs that became available
only after earlier search feedback; it is not a live scheduler measurement.

| Backend | CUDA capacity | Replay layout | Median time (s) | Native CUDA solve calls |
| --- | ---: | --- | ---: | ---: |
| CUDA | 128 | Submitted | 8.396 | 88 |
| CUDA | 512 | Submitted | 8.542 | 88 |
| CUDA | 128 | Pooled | 2.528 | 12 |
| CUDA | 512 | Pooled | 1.492 | 4 |
| CPU, 12 workers | — | Submitted | 2.590 | — |
| CPU, 12 workers | — | Pooled | 1.727 | — |

Increasing capacity alone leaves the actual small submissions unchanged. Pooling
reduces CUDA replay time by about 5.6× relative to the capacity-128 submitted
case. The capacity-512 pooled case is about 1.16× faster than the corresponding
CPU replay. These are fixed-input pipeline comparisons, not MCTS speedups.
Native execution accounts for about 7.8 seconds of the small-submission CUDA
case and about 1.1 seconds of the capacity-512 pooled case: insufficient work per
call is the main issue in this workload.

All GPU poses, residuals, convergence/stage statuses and filter decisions match
exactly across capacities, layouts, warmups and measured repetitions. There are
278 usable GPU results, 151 action-filter acceptances and nine geometry failures,
with zero CPU pose calls or retries. CPU produces 162 acceptances: 149 are shared,
13 are CPU-only, two are GPU-only, and 123 attempts are rejected by both paths.
Across the 278 common valid results, median translation difference is 2.76 mm,
95th percentile is 72.0 mm, and maximum is 320 mm. Thus numerical/optimizer
agreement is not uniform, even though batching itself changes no GPU outcomes.
These action-filter counts do not include physical validation.

### Equal-budget search and larger GPU proposals

Live searches start from the same saved eight-stone root, with seeds 0 and 1,
a 60-second limit and five seconds reserved for final validation. Each process
starts a fresh tree. CPU simulation retains 12 workers. Search often returns
near 55 seconds once the generation deadline is reached; none of these runs
exceeded the total budget. The benchmark uses a high iteration ceiling to let
the time budget govern exploration. Completed iterations alone are not a useful
quality measure, especially when all root actions are rejected.

The default root CEM population is 96, elite count 24, three rounds, and 12
retained children. The larger GPU experiment uses population 512 and elite count
128, preserving the elite fraction and other search settings. Actual root
submissions change from 96 followed by four batches of 48 to 512 followed by four
batches of 256. CUDA workspace capacity is raised from 128 to 512 for this case.
This changes the search policy as well as workload size; exact tree equality is
not expected.

| Backend / root population | Seed | Elapsed (s) | Pose proposals | Evaluated candidates | Failed evaluations | Selected immediate reward | Selected target IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU 12 workers / 96 | 0 | 55.902 | 890 | 140 | 52 | 0.982 | 0.10256 |
| CPU 12 workers / 96 | 1 | 55.266 | 840 | 147 | 60 | 1.361 | 0.10531 |
| CUDA capacity 128 / 96 | 0 | 55.209 | 586 | 149 | 40 | 1.746 | 0.10767 |
| CUDA capacity 128 / 96 | 1 | 55.651 | 736 | 115 | 42 | 1.373 | 0.10533 |
| CUDA capacity 512 / 512 | 0 | 56.448 | 1,897 | 109 | 54 | 2.485 | 0.10906 |
| CUDA capacity 512 / 512 | 1 | 55.381 | 1,888 | 112 | 50 | 1.870 | 0.10776 |

All six searches reach depth three and select a physically validated ninth
placement. Increasing GPU proposals improves the selected immediate reward and
IoU in these two seeds, but reduces the number of candidate evaluations and
successful evaluations. The larger population uses about 34 seconds for pose
proposal generation and 19–20 seconds for simulation, versus 25–33 and 21–27
seconds for default CUDA. Two seeds and a single placement horizon cannot
establish a general improvement in final stacking quality or search efficiency.
The larger population does establish that the GPU can evaluate substantially
more alternatives within the same budget, with no CPU pose retries.

The next application change should distinguish the number of proposals solved
from the number of children retained at deeper nodes. Currently `_expand_many`
limits each request to `min(expansion_room, generation_batch_size)`, and widening
often allows only a few children. Raising CUDA capacity or a generation limit
already above that room cannot fill the GPU. A larger proposal pool per parent,
ranked down to the existing child allowance, can preserve tree width and CPU
simulation allocation while supplying useful GPU work. This needs its own
multi-seed quality and deadline comparison; offline pooling alone does not
validate that scheduling policy.

The harness adds `--capture-frontier`, `--mode frontier`, submission-preserving
and pooled replay, plus `--root-proposals` for the benchmark-only CEM override.
The report retains input/binary/application hashes, timing samples, search and
simulation counters, output hashes, exact GPU comparisons and the historical
root failures. Diagnostic round-trip and scene-identity checks pass. All replay
runs are deterministic, and the recorded application source hashes and native
binary match across the search/replay comparison set.

### Host scene reuse and single result construction

The [host-reuse report](../benchmarks/results/cuda-posegen-host-reuse.json)
measures the next two recommendations sequentially. The retained change is in
stacking-apps: each CUDA chunk prepares placed native bodies and boundary roles
once per distinct parent scene, then reuses those inputs across proposals and
continuation stages. The cache lives only for that chunk; different MCTS branches
remain separate even when their body IDs match. Candidate poses still change
at every continuation stage.

CUDA status and diagnostics are now finalized before constructing
`PlacementSolveResult`. This removes repeated reconstruction and deep copying
while preserving independently owned pose and diagnostic arrays.

| Frozen GPU workload | Before (s) | After (s) | Elapsed reduction |
| --- | ---: | ---: | ---: |
| Recorded22, 2,048 proposals, capacity 2,048 | 11.022 | 9.256 | 16.0% |
| Mixed frontier, 287 attempts, pooled capacity 512 | 1.492 | 1.361 | 8.8% |
| Empty scene, 2,048 proposals, capacity 2,048 | 2.110 | 2.084 | Approximately unchanged |

Each row uses one warmup and three timed repetitions. Recorded22 has a fresh
before measurement with the same native binary; mixed and empty before values
are the previous recorded runs. Timings include initialization, continuation,
native execution, result conversion and action filters, excluding sampling,
setup and simulation. Offline mixed pooling does not measure live MCTS latency.
All recorded GPU poses, residuals, statuses and filter decisions match exactly.
Recorded22 retains 1,877 usable results and 875 action-filter acceptances;
mixed replay retains 278 usable results and 151 acceptances. There are no CPU
pose calls or retries.

A separate host phase run takes 9.241 seconds, including 5.956 seconds in native
solve calls. Exclusive problem construction falls from the earlier profile's
0.933 seconds to 0.039 seconds, scene construction from 0.171 to 0.036 seconds,
and diagnostic attachment from 0.444 to 0.001 seconds. Final result conversion
still costs 1.097 seconds and candidate output construction 1.029 seconds.
Those ownership costs remain real. The earlier phase profile predates contact
tiling, so its native time must not be attributed to this host change.

The second experiment specializes force updates for exactly diagonal wrench
weights, retaining the general matrix path otherwise. Bitwise force comparisons,
CPU reference tests and frozen posegen comparisons pass; body/tail kernels stay
at 40 registers with no stack or local memory. However, the trial's median
9.231 seconds versus the saved native control's 9.252 seconds differs by only
0.22%, within the run variation. The specialization was removed and the original
kernel rebuilt: no useful acceleration was established.

Final validation passes all 85 selected application tests, including native CUDA,
scene-cache lifetime, branch isolation and diagnostic ownership checks, plus
all three CUDA force/posegen/binding CTests. The subsequent DSF lifetime and
parallel graph experiments are documented below.

### DSF lifetime experiments and parallel graph selection

The [graph-selection report](../benchmarks/results/cuda-posegen-graph-selection.json)
records recommendations 3 and 4 separately. Parallel graph selection is retained;
the DSF experiments were implemented, measured and reverted.

Four DSF variants were investigated:

- Separating direction optimization from derivatives lowered queued contact
  registers from 143 to 120/122, with zero stack/local allocation. Geometry and
  posegen tests passed, but the frozen recorded22 workload changed: geometry
  failures rose from 171 to 185 and usable results fell from 1,877 to 1,863.
  Its timing is not a valid same-work speedup, so the split was rejected.
- Retaining only two old-support scalars before trial evaluation preserved exact
  outputs, but left queued contact registers at 143 and did not improve native
  solve time.
- A four-block launch bound reduced registers to 128 but introduced 24/48-byte
  stack frames in the queued contact/Hausdorff kernels. It was rejected before
  timing.
- Staging the first support in warp-local shared memory preserved exact outputs
  and reduced contact registers to 141, but did not improve native solve time.
  The scalar and shared variants each received one timed screening run.

The original DSF kernels remain in use. Register counts alone did not identify
a useful improvement on these workloads.

Graph selection now uses one cooperating block per scene. Threads validate
pairs in parallel, reduce the earliest failing query, and compact contacts with
CUB prefix scans in the original ground/scene-pair/candidate-pair order. One
warp per body ranks its incidences in contact order, then a body prefix scan
assigns their final offsets. The small connectivity union loop stays serial in
the original pair order. Floating-point force reductions and warm-start contact
identities retain their order. Contact overflow still reports the first excess
contact, while incidence overflow reports the required total.

On the same recorded22 pool of 2,048 proposals at capacity 2,048:

| Measurement | Fresh baseline | Parallel selection |
| --- | ---: | ---: |
| Median full pipeline | 9.249 s | 8.895 s |
| Median native solve calls | 5.953 s | 5.616 s |
| Graph kernel time in trace | 0.552 s | 0.210 s |

The full pipeline improves 3.8%, native solve time 5.7%, and traced graph time
62.0%. The baseline and changed binaries use the same updated apps adapter.
Pipeline measurements use one warmup and three timed repeats; kernel attribution
uses a separate one-repeat CUDA trace. Query kernel time is essentially unchanged
(1.213 versus 1.209 seconds). Profiling waits overlap GPU work and must not be
added to kernel totals.

The graph kernel still uses 56 registers with zero stack/local allocation and
adds 1,700 bytes of shared storage per block. No persistent workspace allocation
is added. Frozen GPU poses, residuals, statuses and filter decisions match exactly:
recorded22 retains 1,877 usable results and 875 acceptances, with zero CPU retries.
The 287-request mixed frontier also matches exactly under both layouts: pooled
replay takes 1.333 seconds and the 22 original submissions take 8.060 seconds.
The empty-scene pool takes 2.085 seconds, approximately unchanged. These replay
measurements exclude physical simulation and do not establish a live MCTS
quality improvement.

All four CUDA geometry/force/posegen/binding CTests pass. Added capacity tests
exercise 136 geometries with limits of 127, 128 and 135, spanning scan tiles.
Posegen passes Compute Sanitizer memcheck, racecheck, initcheck and synccheck
with zero reported errors or hazards. Existing tests also cover reordered and
mixed batches, warm starts, failures, and comparison against CPU objectives.
