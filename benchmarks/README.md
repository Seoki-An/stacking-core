# Posegen CPU workload baseline

Step 1 of the [GPU design](../docs/gpu-design.md) is implemented as opt-in native
profiling plus self-contained consumer workload capture and replay. The corpus
contains 384 proposals and 1,536 native continuation-stage solves. Replay
requires stacking-core and NumPy; it does not require stacking-apps or its assets.

## Local measurements

Measured with a Release build on an AMD Ryzen 9 9900X, 12 cores / 24 logical
CPUs, using the existing consumer count of 12 workers. BLAS/OpenMP thread counts
were set to one. Each mode has an untimed warmup and three measured repetitions;
the table gives median elapsed time for 256 stage solves per case. Benchmark
cases and modes ran sequentially. These are CPU measurements, not GPU speedups.

| Frozen workload | Proposals | Serial | 12 workers | Ratio |
| --- | ---: | ---: | ---: | ---: |
| Tabletop empty | 64 | 408.19 ms | 52.91 ms | 7.71× |
| Tabletop recorded three-body scene | 64 | 2954.39 ms | 357.23 ms | 8.27× |
| Excavator empty | 64 | 318.97 ms | 41.42 ms | 7.70× |
| Excavator synthetic ten-body grid | 64 | 2475.43 ms | 317.28 ms | 7.80× |
| Excavator recorded twenty-two-stone scene | 64 | 4761.77 ms | 636.92 ms | 7.48× |
| Excavator thirty-stone stress scene | 64 | 6326.30 ms | 924.90 ms | 6.84× |

Each case uses two batches of 32 proposals and the consumer's four continuation
stages. A stage's actual input pose and configuration are frozen, including
per-candidate gap-feedback weights. The comparison preserves separate solver
instances and the exact per-worker order/cache histories even in serial mode.
It measures identical work under different execution concurrency.

The timed interval includes configuration assignment, native solves, Python
call overhead, and worker dispatch (including first-batch thread startup).
Model and snapshot reconstruction, generator construction, result validation,
and executor shutdown are outside it. Solvers start fresh for each repetition;
their caches warm naturally within that repetition. Per-call latency and each
batch's elapsed time are retained in the raw reports. Do not add overlapping
threaded call durations to obtain wall time.

These timings exclude proposal sampling, initialization, filtering, CEM
ranking, simulation, and tree operations. Capture-time batch durations include
some of those operations plus instrumentation, so they are not an uninstrumented
end-to-end application baseline. Frozen stage replay also does not recompute a
new continuation schedule from changed solver outputs; it is a controlled
numerical/throughput benchmark for future backends.

## Observed capacity and iteration distributions

Counts include every evaluated trial, including rejected poses and the initial
pose. Body/geometry counts include the target, which is excluded from the
physical force graph. Pair counts are retained middle-phase geometry pairs at
the candidate margin, including background pairs. Force factors include
separated contacts admitted by the solver's margin and analytical ground
supports; they differ from the final result's reported touching contacts.

| Workload | Max bodies | Max geometries | Max pairs | Max force factors | Max incidences | Max body degree |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tabletop empty | 2 | 6 | 0 | 5 | 5 | 5 |
| Tabletop recorded three-body scene | 5 | 16 | 75 | 65 | 116 | 49 |
| Excavator empty | 2 | 5 | 0 | 4 | 4 | 4 |
| Excavator synthetic ten-body grid | 12 | 31 | 169 | 103 | 191 | 35 |
| Excavator recorded twenty-two-stone scene | 24 | 61 | 538 | 96 | 175 | 24 |
| Excavator thirty-stone stress scene | 32 | 88 | 991 | 102 | 188 | 22 |

| Workload | Objective evaluations | Force iterations p50 | p95 | p99 | Max | Force nonconverged evaluations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tabletop empty | 12389 | 1 | 21 | 166.6 | 1000 | 23 |
| Tabletop recorded three-body scene | 7966 | 18 | 577 | 1000 | 1000 | 145 |
| Excavator empty | 10895 | 1 | 30 | 124.12 | 572 | 0 |
| Excavator synthetic ten-body grid | 6085 | 3 | 245 | 408 | 556 | 0 |
| Excavator recorded twenty-two-stone scene | 6944 | 8 | 252 | 333 | 497 | 0 |
| Excavator thirty-stone stress scene | 6468 | 3 | 280 | 443.66 | 767 | 0 |

Percentiles use NumPy's linear interpolation; fractional iteration percentiles
are not fractional solver sweeps. Raw reports also contain min/max/sum and
p50/p95/p99 for scene sizes, per-body geometry counts, DSF node counts,
background pairs/contacts, body degrees, outer iterations, phase durations,
and solve/call times. Per-body and DSF distributions are weighted by their
occurrences in stage inputs; they are not unique catalog counts.

The largest sampled DSF has 30 nodes for tabletop and 48 for excavator. A
32-node-only collision kernel would therefore miss supported consumer inputs.
More significantly, a single body reaches degree 49 in a scene containing only
five bodies including the target. The proposed bounded incidence representation
is preferable to assuming a small constant degree from body count alone.

The separate instrumented serial pass attributes the recorded tabletop
three-body workload to approximately 1.274 s of candidate collision work,
1.152 s of force solves, 0.109 s of graph assembly, and 0.373 s of other objective
work. Empty-scene force solves are a small fraction of evaluation time; most
work there is in other objective terms, including target support/Hausdorff
optimization. This supports keeping the full objective on-device rather than
expecting an isolated force-kernel port to deliver the whole acceleration.
These phase timings include instrumentation and are separate from the baseline.

Convergence is preserved as data. Completing a native call does not imply
convergence. The capture generator accepted 4/64 tabletop-empty proposals,
44/64 tabletop-placed proposals, 64/64 in the empty and ten-body excavator
cases, and 58/64 in each of the recorded twenty-two-stone and synthetic
thirty-stone excavator cases under the filters composed by this diagnostic
generator. Those counts are not simulation
success rates or full MCTS root-filter acceptance rates. Intermediate-stage
nonconvergence is not equivalent to final proposal rejection.

The recorded three-body state comes from stacking-apps
`tests/fixtures/planning/active_floor_step4.json`. The excavator grid is a
[synthetic stress case](scenes/excavator-grid10.json) with consumer geometry and
profiles; it is not a simulation-validated stack or an observed MCTS branch.
The capture invokes each platform's action generator directly, without running
CEM, MCTS, or additional filters supplied by MCTS composition. These initial
workloads exercise empty and contact-rich scenes but do not establish capacity
bounds for every production branch. Collect deeper real branch states before
fixing production caps. Overflow checks remain required.

## Recorded twenty-two-stone excavator workload

The [scene fixture](scenes/excavator-recorded22.json) uses checkpoint 22 from
stacking-apps `.stacks/excavator_test_30.stack`. Despite the filename, this
checkpoint contains 22 placed stones out of a 49-object inventory. It records
`simulation_settled=true`, `failed=false`, and `terminated=false`. The fixture
was extracted from a consistent, read-only SQLite backup and retains all
committed poses without additions. Its metadata records the snapshot checksum
and context hash. This is a recorded planning state, not evidence of physical
robot execution.

The [frozen workload](data/excavator-recorded22.json.gz) uses current consumer
profiles, seed zero, and two batches of 32 proposals, producing 256 native
continuation stages. It does not replay the historical MCTS search. The direct
generator accepted 58/64 proposals; six failed the gap filter. All inputs
contain 24 bodies including the candidate and target, at most 61 geometries,
538 retained geometry pairs, 96 force factors, and 175 incidences. The maximum
body degree is 24, and the force graph has at most 23 nodes. These observations
fit the proposed Small GPU workspace, with eight body slots remaining.
Overflow checks are still required for other poses and descendant scenes.

The [report](results/excavator-recorded22.json.gz) measures a serial median of
4.762 s and a 12-worker median of 0.637 s (7.48×), with threaded repetitions
ranging from 0.628 to 0.642 s. These times cover 64 proposals / 256 native
stages, not the original 22-placement run. All ordinary serial, threaded, and
profiled results match the frozen references under the existing strict
comparison policy, including discrete profile counts. There are 6,944
objective evaluations, no nonconverged force evaluations, and 11 nonconverged
outer-stage solves. Force iterations have p50 8, p95 252, p99 333, and maximum
497; intermediate-stage nonconvergence remains part of the recorded workload.

In the separate instrumented serial pass, objective evaluation totals 4.567 s:
force solution 2.337 s (51.2%), collision 1.857 s (40.7%), graph assembly
0.078 s, and other objective work 0.295 s. Setup adds 0.175 s. This recorded
scene supports accelerating both force solution and collision; the proposed
GPU benefit should not be estimated from force-solver time alone.

Reproduce using the retained scene or replay without stacking-apps:

```sh
python benchmarks/posegen_workload.py capture --platform excavator \
  --scene benchmarks/scenes/excavator-recorded22.json \
  --batch-size 32 --batches 2 --seed 0 \
  --output /tmp/excavator-recorded22-workload.json.gz
python benchmarks/posegen_workload.py replay \
  --input benchmarks/data/excavator-recorded22.json.gz \
  --repeats 3 --output /tmp/excavator-recorded22-baseline.json.gz
```

## Thirty-stone excavator workload

The [scene fixture](scenes/excavator-stress30.json) starts with the 26 placed
stones in stacking-apps `.stacks/excavator_plan1.stack`, checkpoint 26. All 26
recorded poses remain unchanged. One consumer generator initialized with seed
zero produces four successive 32-proposal batches. Each adds its first accepted posegen proposal: objects
51, 13, 9, and 45.
These four additions are **not simulation validated**. An earlier diagnostic
attempt rejected its first 24 long-simulation transitions for containment or
motion limits and was stopped. No successful 30-stone MCTS run is claimed.
The fixture retains the source run checksum, context hash, exact poses, and
extension counts. Current consumer profiles are used for capture.

The [frozen workload](data/excavator-stress30.json.gz) contains another two
32-proposal batches at this fixed 30-stone state, with all 256 continuation
stages. The generator accepted 58/64 proposals; six failed its gap filter.
Ordinary serial, ordinary threaded, and profiled replay all match the saved
outputs under the existing strict tolerances. There are 6,468 objective
evaluations, no nonconverged force evaluations, and 16 nonconverged outer-stage
solves. Those intermediate stages are still retained in the workload.

The [report](results/excavator-stress30.json.gz) gives a serial median of
6.326 s and a 12-worker median of 0.925 s (6.84×). The three threaded repetitions
range from 0.752 to 0.970 s. These are times for 64 proposals / 256 native stages,
not for placing 30 stones or running MCTS. In the separate profiled serial pass,
objective evaluation totals 6.147 s: collision 2.833 s (46.1%), force solution
2.820 s (45.9%), graph assembly 0.153 s, and other objective work 0.341 s.
Setup adds 0.356 s. Both collision and force work need GPU acceleration for
this workload; force-only timing does not represent the whole opportunity.

Every input has 32 bodies: 30 placed stones, the candidate, and the target.
The force graph has at most 31 nodes. Peaks of 88 geometries, 991 retained
geometry pairs, 102 force factors, and 188 incidences fit the proposed Small
workspace, but its 32-body limit has no room for another placed stone. Select
Medium for deeper branches once they exceed that limit. This scene has fewer
force contacts than the synthetic ten-body grid despite many more retained
geometry pairs; stone count alone cannot predict contact capacity or runtime.
Neither stress scene establishes a production upper bound.

Reproduce the capture and replay from the retained fixture:

```sh
python benchmarks/posegen_workload.py capture --platform excavator \
  --scene benchmarks/scenes/excavator-stress30.json \
  --batch-size 32 --batches 2 --seed 0 \
  --output /tmp/excavator-stress30-workload.json.gz
python benchmarks/posegen_workload.py replay \
  --input benchmarks/data/excavator-stress30.json.gz \
  --repeats 3 --output /tmp/excavator-stress30-baseline.json.gz
```

## Reproduction

Build the Release extension and tests using a Python environment containing
nanobind and NumPy:

```sh
cmake -S . -B build-profile -DCMAKE_BUILD_TYPE=Release \
  -DSTACKING_CORE_BUILD_PYTHON=ON -DPython_EXECUTABLE="$(command -v python)"
cmake --build build-profile --target stacking-core-python stacking-core-posegen-test -j 6
export PYTHONPATH="$PWD/build-profile/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ctest --test-dir build-profile -R 'posegen|stacking-core-python-test' --output-on-failure
```

Replay a checked-in workload. Output paths must be new, to avoid overwriting a
reference measurement:

```sh
python benchmarks/posegen_workload.py replay \
  --input benchmarks/data/tabletop-placed3.json.gz \
  --repeats 3 --output /tmp/tabletop-placed3-baseline.json.gz
```

Capture uses the sibling stacking-apps checkout by default, or `--apps PATH`:

```sh
python benchmarks/posegen_workload.py capture --platform excavator \
  --batch-size 32 --batches 2 --seed 0 \
  --output /tmp/excavator-empty-workload.json.gz
python benchmarks/posegen_workload.py capture --platform tabletop \
  --scene ../stacking-apps/tests/fixtures/planning/active_floor_step4.json \
  --batch-size 32 --batches 2 --seed 0 \
  --output /tmp/tabletop-placed-workload.json.gz
```

A supplied scene is JSON containing `placed`, a list of `object_id` and scalar-last
`pose` records. Capture freezes original constructor poses, not already
normalized snapshot quaternions: normalizing the latter a second time can alter
roundoff and affect the next continuation stage. The capture adapter currently
supports the consumer's identity-oriented fixed target and explicitly rejects
other fixed-body rotations for which it cannot recover the constructor input.

Archives contain geometry nodes/materials, inertials, model/entity IDs, motion,
mobility, scene frame, solve roles, all native settings including force method,
ordered worker streams, reference outputs, and per-evaluation traces. Source
revisions/diff hashes, asset hashes, native binary hash, and harness hash are
recorded. Replay reports additionally record workload checksum, processor,
affinity, Python version and thread settings. Floating comparisons use
`rtol=1e-9`, `atol=1e-10`; discrete diagnostics and trace counts must match.
Both ordinary and profiled execution are checked, including forces, points,
normals, net wrenches, objectives, and poses. A changed reference result raises
an error and prevents a misleading timing report from being written.

The checked-in [inputs](data/) and [reports](results/) are gzip-compressed JSON.
Inspect them with Python's `gzip` and `json` modules. Future GPU algorithms may
need a separate, explicitly justified accuracy policy; this CPU replay contract
must not be silently relaxed to accommodate them.

## Native profiling interface

```cpp
posegen_profile_t profile;
auto result = generator.solve(problem, &profile);
```

```python
result, profile = generator.solve_profiled(problem)
```

The existing `solve(problem)` path does not collect timings or allocate trace
records. A supplied trace is reset each call. `setup_seconds` includes validation
and background preparation or cache reuse. Each evaluation records candidate
collision work, graph/component assembly, force solution, and inclusive
`evaluation_seconds`; `solve_seconds` includes setup and outer optimization.
Inclusive durations must not be summed with their constituent phase times.
Cached background pair/contact counts are still reported on scene reuse.

Python also exposes read-only `PosegenProblem` scene/roles and a snapshot's body
list for capture. Returned body values share immutable models but do not expose
mutable access to the canonical snapshot. No CUDA target or numerical solver
algorithm is introduced in this step.

## CUDA preparation checks

A CUDA-enabled build additionally runs `stacking-core.cuda-workload-packing`.
It uploads all 256 frozen stages of the recorded 22-stone excavator case,
checks body/geometry counts and immutable model reuse, and deliberately tests
an undersized workspace. It requires neither stacking-apps nor the original
`.stack` file. It exercises packing only.

Step 3 adds `stacking-core.cuda-workload-geometry` and
[test_cuda_geometry.py](test_cuda_geometry.py). It reconstructs one scene per
worker from tabletop-placed3 and excavator-recorded22 and compares GPU geometry
against the native CPU implementation: supports, broad/middle-phase pairs, and
6,368 contact features and 5,816 resolved pose Jacobians. The other 552
near-zero-gap contacts are explicitly flagged as having unresolved FP32
derivatives; their CPU gaps are checked against the resolution bound.
Python also exercises batched queries,
candidate-second ordering, metadata mapping, and reusable result buffers.
For the initial comparison, sharpness is capped at 24 in an in-memory test copy;
the corpus and recorded CPU solver outputs are unchanged. This is not a full
solver replay or a speed benchmark. See the [geometry API and numerical
limits](../docs/gpu-design.md#implemented-gpu-geometry-queries-step-3).

## FP32 geometry throughput

`stacking-core-cuda-query-benchmark` measures warmed query upload, kernel execution,
and result download for synthetic 32-node, sharpness-20 DSF contacts at batch sizes
32, 128, and 512. Scene upload and initial allocation are excluded. Build it with
`cmake --build build-cuda --target stacking-core-cuda-query-benchmark`, then run
`build-cuda/test/cuda/stacking-core-cuda-query-benchmark`.

[Recorded results](results/cuda-geometry-fp32.json) compare five alternating runs
of the initial FP64 prototype and revised FP32 implementation on the RTX 5060 Ti.
The revised implementation is 14.6–31.6× faster for these query batches, combining
precision, data-ownership, and numerical changes. All benchmark queries converge
within the same 1e-6 direction tolerance in five iterations. This is not a full
posegen, force-solver, simulation, or MCTS benchmark.

## Frozen GPU force graphs (Step 4)

`test_cuda_force.py` exports all 256 saved stage inputs from each of
`tabletop-placed3` and `excavator-recorded22` to the native CUDA force test.
The native test constructs the CPU contact graph at each input pose and compares
independent CPU and FP32 GPU graph ADMM solves, with the saved force settings.
Sharpness is capped at 24 in the test copy; original fixtures are unchanged.
This tests frozen lower-level force problems, not complete GPU posegen.

```bash
ctest --test-dir build-cuda -R 'cuda-(force|workload-force)$' --output-on-failure
```

The checks cover 25,289 contacts across 512 graphs, force-value and residual
parity, independent cone/value reconstruction, explicit warm starts, adaptive
beta, iteration limits, padded batches, overflow, and numerical failures.
See [Step 4 acceptance evidence](../docs/gpu-design.md#step-4-validation) for
counts, tolerances, register use, and memory. Printed timings are diagnostic:
the CPU interval includes reference construction/checks, so their ratio is not
a solver speedup measurement. The machine-readable validation record is
[`cuda-force-fp32.json`](results/cuda-force-fp32.json).

## Experimental full GPU posegen (Step 5)

`cuda_posegen.py` reports CPU/GPU initial evaluations and complete independent
solves for all 512 saved stage inputs. It caps sharpness at 24 in memory and
recomputes CPU references; it does not change the corpus. It reports numerical
mismatches and unresolved jobs instead of converting them into passing parity
assertions. It does not replay propagated four-stage schedules or apps filters.

```bash
cmake --build build-cuda --target stacking-core-cuda-posegen-test stacking-core-python
PYTHONPATH=build-cuda/python:benchmarks python benchmarks/cuda_posegen.py \
  --reference build-cuda/test/cuda/stacking-core-cuda-posegen-test \
  --output benchmarks/results/cuda-posegen-fp32.json
ctest --test-dir build-cuda -R 'cuda-posegen$' --output-on-failure
```

[Recorded diagnostics](results/cuda-posegen-fp32.json) and
[the implementation/acceptance notes](../docs/gpu-design.md#experimental-batched-gpu-posegen-step-5)
explain the remaining FP32 feature-selection and precision limits. The native
test executable without a workload argument runs the synthetic regression
suite; with an exported workload it emits diagnostic JSON. Constructor memory
allocation is excluded from benchmark timing. CPU timings use a fresh solver
per frozen input, so they are not the cached/threaded consumer baseline.

## GPU scheduling regression comparison

Use `cuda_posegen_regression.py` before and after an optimization, preserving
the original build/package so both binaries can be rerun. It compares all
exposed GPU result fields exactly across the two retained 256-input workloads.
It caps DSF sharpness at 24 in memory and keeps Small capacities unchanged.
A warmup precedes five measured solves; allocations and validation are excluded.

```sh
PYTHONPATH=build-cuda/python python benchmarks/cuda_posegen_regression.py \
  --output /tmp/posegen-before.json.gz
# Rebuild the optimized implementation, then:
PYTHONPATH=build-cuda/python python benchmarks/cuda_posegen_regression.py \
  --reference /tmp/posegen-before.json.gz --output /tmp/posegen-after.json.gz
```

The harness exits unsuccessfully on changed outputs or nondeterministic
repetitions. Keep the full captures when investigating differences; the compact
[checked-in scheduling report](results/cuda-posegen-scheduling.json) stores
output hashes and timings. See the [design notes](../docs/gpu-design.md) for
queue/graph details and the remaining FP32 CPU-parity limitations.

## Live stacking-apps continuation and search

`cuda_apps.py` loads the sibling stacking-apps checkout and its real excavator
assets, solver profiles and placement filters. It measures complete four-stage
continuation with unchanged sharpness and tolerances. CUDA runs now assert that
no CPU pose solve is invoked and report invalid candidates and their reasons.
It records rejected candidates as well as accepted candidates, retry reasons,
GPU/CPU call times, candidate outputs and source/binary identities.

```sh
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 python benchmarks/cuda_apps.py \
  --backend cuda --batch 128 --output /tmp/apps-replay.json
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 python benchmarks/cuda_apps.py \
  --backend cpu --scene benchmarks/scenes/excavator-recorded22.json \
  --proposals 128 --output /tmp/apps-recorded22-cpu.json
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 python benchmarks/cuda_apps.py \
  --mode search --backend cuda --batch 128 --seed 0 --steps 3 --seconds 15 \
  --output /tmp/apps-search-cuda.json
```

Empty-scene replay captures the proposals from a seeded two-iteration CPU search,
then replays them with one untimed warmup and three measured repetitions. For a
recorded scene it freezes the platform sampler's first `--proposals` proposals.
Compare proposal hashes across runs. `--reference` requires exact replay output
agreement with a saved GPU report using the same adapter policy; CPU comparison
is a separate quality analysis. Removing CPU retries intentionally changes some
outputs relative to the historical hybrid reports.
Search mode runs independent trees under equal per-step time limits and records
actual time, which may exceed a deadline while native work completes. Results
include physical final validation, but no robot motion or hardware execution.

The [historical Step 6 report](results/cuda-step6.json),
[GPU-only follow-up](results/cuda-posegen-gpu-only.json), and
[interpretation](../docs/gpu-step6.md)
retain the measurements and qualification limits. GPU/CPU timer sums may overlap
in threaded CPU mode; do not add them to wall time. Changing the benchmarking
chunk size is local to that process and does not rewrite app configuration.

For a large-pool capacity comparison, `--mode throughput` samples exactly
`--proposals` independent candidates from the platform proposal stream, including
for an empty scene. It does not run a search to capture its proposals or duplicate
inputs to fill the batch. The same pool is submitted at each capacity:

```sh
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 python benchmarks/cuda_apps.py \
  --mode throughput --backend cuda --batch 128 --proposals 512 \
  --output /tmp/throughput-128.json
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 python benchmarks/cuda_apps.py \
  --mode throughput --backend cuda --batch 512 --proposals 512 \
  --reference /tmp/throughput-128.json --output /tmp/throughput-512.json
```

Repeat at capacity 256 and with `--backend cpu` for the 12-worker reference.
Add `--scene benchmarks/scenes/excavator-recorded22.json` to every command for
the dense scene. Use separate output/reference files for each scene. The
harness rejects unavailable proposal counts and nondeterministic repetitions.
In throughput mode it raises the benchmark-only per-object sampling count when
needed to fill the requested pool, and rejects duplicate proposals. This leaves
production settings unchanged. The report records the sampling count and number
of unique proposals; compare capacities using the same pool size and seed.
Its wall time includes pose initialization, four-stage continuation, data
transfers and action filtering, and excludes asset loading, allocation,
proposal sampling and physical simulation. Native-call times include native
preparation/transfers; they are not kernel-only event timings.

`usable_per_second` counts valid pose results before action filters;
`accepted_per_second` counts filter survivors before physical validation.
`gpu_batches` records actual submitted stage sizes and call latencies (later
stages can shrink after failures). Driver process-memory snapshots are taken
outside timing after setup and each run. They include context/model/graph
memory beyond `workspace_bytes`, but are **not a sampled peak or whole-device
usage**; unavailable driver reporting is recorded as null. Three measured runs
support a median comparison, not a reliable tail-latency estimate.

The [512-proposal throughput report](results/cuda-posegen-throughput.json) retains
all repetitions, submitted stage sizes, memory observations, input/output hashes
and CPU controls for capacities 128, 256 and 512. Its
[interpretation](../docs/gpu-step6.md#large-pool-capacity-scaling) distinguishes
capacity-preserving GPU results from CPU/GPU acceptance differences.

For host attribution, reuse the same saved capacity-512 reference:

```sh
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 python benchmarks/cuda_apps.py \
  --mode throughput --backend cuda --batch 512 --proposals 512 \
  --scene benchmarks/scenes/excavator-recorded22.json --host-profile phases \
  --reference /tmp/throughput-scene22-512.json --output /tmp/host-phases-scene22.json
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 python benchmarks/cuda_apps.py \
  --mode throughput --backend cuda --batch 512 --proposals 512 \
  --scene benchmarks/scenes/excavator-recorded22.json --host-profile calls --repeats 1 \
  --reference /tmp/throughput-scene22-512.json --output /tmp/host-calls-scene22.json
```

`phases` wraps preparation, scene/configuration construction, native calls,
result conversion and individual filters with nested wall timers. Use exclusive
times for an additive breakdown; inclusive parent times overlap child phases.
`calls` runs cProfile only for the measured repetitions and saves top call rows
in JSON plus a `.repeat-N.prof` file beside the report for full caller/callee
inspection. It adds substantial overhead; use it for call counts and paths,
and keep the phase/normal timings separate. Both modes exclude report export,
VRAM queries, proposal sampling and setup, and require serialized CUDA replay
or throughput mode. They preserve all normal output/reference assertions.

The [host profiling report](results/cuda-posegen-host-profile.json) and
[findings](../docs/gpu-step6.md#host-side-profiling) identify the repeated
fixed-scene work; the profiling change itself makes no production optimization.

The subsequent [scene-reuse report](results/cuda-posegen-scene-reuse.json) measures
placed-bound preparation first, then active-floor context preparation. It keeps
the intermediate phase timings, final uninstrumented GPU/CPU controls and exact
output comparisons against the original pools. The
[implementation notes](../docs/gpu-step6.md#implemented-batch-local-scene-reuse)
describe context lifetime, mixed-state isolation and the regression checks.

The [2,048-proposal capacity sweep](results/cuda-posegen-large-batch.json) extends
this comparison to capacities 512, 1,024 and 2,048 with fresh CPU controls.
For example, use separate files for this larger pool:

```sh
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 python benchmarks/cuda_apps.py \
  --mode throughput --backend cuda --batch 512 --proposals 2048 \
  --scene benchmarks/scenes/excavator-recorded22.json --output /tmp/large-512.json
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 python benchmarks/cuda_apps.py \
  --mode throughput --backend cuda --batch 2048 --proposals 2048 \
  --scene benchmarks/scenes/excavator-recorded22.json \
  --reference /tmp/large-512.json --output /tmp/large-2048.json
```

Also run capacity 1,024 and `--backend cpu`; omit `--scene` for the empty control.
The [results](../docs/gpu-step6.md#capacity-scaling-beyond-512) show that 2,048
fits in 16 GB VRAM but slows the dense workload relative to capacity 1,024.
All GPU records match exactly across capacities. Production capacity is unchanged.

For native attribution, the harness can bracket the first measured repeat for
Nsight Systems after its ordinary warmup:

```sh
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 nsys profile \
  --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --output=/tmp/native-2048 \
  python benchmarks/cuda_apps.py --mode throughput --backend cuda \
  --batch 2048 --proposals 2048 --repeats 1 --cuda-profile \
  --scene benchmarks/scenes/excavator-recorded22.json \
  --reference /tmp/large-512.json --output /tmp/native-2048.json
nsys stats --report cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum \
  --format csv --output /tmp/native-2048 /tmp/native-2048.nsys-rep
```

Repeat at 512 and 1,024, using distinct files. `--cuda-profile` requires the CUDA
runtime shared library to be discoverable by the loader. Node tracing is needed
to see the force-sweep kernels inside graph replays; it adds timing overhead.
CUDA API wait time overlaps device work and must not be added to kernel time.
The [native report](results/cuda-posegen-native-profile.json) retains kernel/API
summaries, scheduled block counts, transfer attribution, trace hashes and exact
output checks. The [analysis](../docs/gpu-step6.md#native-scalability-profiling)
identifies force body updates as the dominant scaling regression and includes
a separate unprofiled contact-padding experiment.

The [force-compaction report](results/cuda-posegen-force-compaction.json) repeats
the same six empty/recorded22 capacity comparisons after active-force scene
compaction, requiring exact matches to each original pool. It retains all final
timings and records the preliminary always-indexed trials. The
[implementation and measured limits](../docs/gpu-step6.md#active-force-scene-compaction)
distinguish the clear empty-scene gains from near-flat dense-scene performance.

The [force-reuse report](results/cuda-posegen-force-reuse.json) measures the next
optimization: reuse the invariant force linear term and accumulate the six
body RHS components in one traversal. It includes a fresh pre-change binary
control at dense capacity 2,048, six final comparisons, exact output checks and
rejected cache-trial evidence. The
[results and validation](../docs/gpu-step6.md#force-sweep-data-reuse) show 7–10%
lower dense-pool latency without additional workspace memory.

The [layout/fusion report](results/cuda-posegen-force-layout-tail.json) records the
next three sequential experiments: rejected cooperative substitution, retained
32-incidence tiles, and retained 256-thread fused tails for at most 64 active
scenes. It includes a fresh pre-change capacity-1,024 control and final capacity
comparisons. The [results](../docs/gpu-step6.md#incidence-layout-and-fused-force-tails)
show that capacity 2,048 becomes fastest for the dense pool while preserving all
recorded GPU outputs and default workspace bytes.

The [contact-layout report](results/cuda-posegen-contact-layout.json) includes a
fresh capacity-2,048 baseline, refreshed phase and cProfile data, and six final
contact-tiling comparisons. The [analysis](../docs/gpu-step6.md#refreshed-host-profile-and-contact-tiling)
separates repeated diagnostic copying in stacking-apps from native execution
and records the approximately 11% dense-pipeline gain from contact tiling.

Capture actual MCTS placement submissions, including the parent scene poses:

```sh
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 python benchmarks/cuda_apps.py \
  --mode search --backend cuda --batch 128 --seconds 60 --steps 1 \
  --scene benchmarks/scenes/excavator-mcts8.json \
  --capture-frontier /tmp/frontier.json.gz --output /tmp/search.json
```

A search may produce no mixed frontier if physical validation rejects every
root candidate. Search reports include placement submission sizes, distinct
state request counts, simulation statistics and budget overshoot. The corpus
preserves the placement inputs; it is not a resumable search checkpoint.
The preserved `scenes/excavator-mcts8.json` root was generated from an empty
scene with eight physically accepted placements. Use it for descendant-search
experiments; the historical recorded22 root currently rejects all tested root
candidates during physical validation.

Replay only submissions containing multiple distinct parent scenes:

```sh
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 python benchmarks/cuda_apps.py \
  --mode frontier --frontier /tmp/frontier.json.gz --backend cuda --batch 128 \
  --output /tmp/frontier-128.json
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 python benchmarks/cuda_apps.py \
  --mode frontier --frontier /tmp/frontier.json.gz --backend cuda --batch 512 \
  --frontier-layout pooled --reference /tmp/frontier-128.json \
  --output /tmp/frontier-pool-512.json
```

The default `submitted` layout preserves the actual submission boundaries.
`pooled` combines recorded independent jobs for an offline throughput experiment;
it does not preserve search feedback barriers or measure live search latency.
Both include initialization, continuation and action filters, excluding physical
simulation. Scene identities include poses, so branches with identical body IDs
remain distinguishable. Capacity/layout comparisons require exact GPU output
records. A separate `--backend cpu` replay measures the current CPU worker path;
its numerical outputs need not match CUDA exactly.

The checked-in `scenes/excavator-mcts-frontier.json.gz` corpus contains 287
proposals from 22 actual mixed submissions and 22 distinct parent scenes,
with nine or ten placed stones. It preserves diagnostic NumPy arrays and their
dtypes, avoiding an artificial change in diagnostic-copy cost during replay.

To test more GPU proposals rather than only a larger workspace:

```sh
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 python benchmarks/cuda_apps.py \
  --mode search --backend cuda --batch 512 --root-proposals 512 \
  --seconds 60 --steps 1 --seed 0 --scene benchmarks/scenes/excavator-mcts8.json \
  --output /tmp/search-population-512.json
```

`--root-proposals` changes the root CEM population and preserves its elite
fraction. Iteration count, retained children, physical validation and deeper
search settings stay at their application values. This is a different search
policy, so compare outcomes under equal time budgets rather than requiring
identical search trees. CUDA capacity alone cannot increase the number of
proposals requested by MCTS.

The [mixed-frontier report](results/cuda-mcts-frontier.json) and
[analysis](../docs/gpu-step6.md#mixed-mcts-frontiers-and-larger-proposal-populations)
retain the capacity/layout replay checks and two-seed equal-budget searches,
including the 512-proposal GPU experiment.

The [host-reuse report](results/cuda-posegen-host-reuse.json) records subsequent
per-parent scene preparation and single result construction in stacking-apps.
Recorded22 capacity-2,048 time drops from 11.02 to 9.26 seconds with exact GPU
output agreement; pooled mixed-frontier replay takes 1.36 seconds. The report
also records a diagonal force specialization that was removed after timings
showed no useful gain. `--host-profile phases` now separates scene preparation
from per-proposal problem construction and final diagnostic attachment.

The [graph-selection report](results/cuda-posegen-graph-selection.json) retains
the subsequent DSF register-lifetime trials and parallel graph measurements.
Graph assembly falls from 0.552 to 0.210 seconds in CUDA traces; the same dense
pipeline falls from 9.25 to 8.89 seconds. Dense, empty and mixed-frontier GPU
records match exactly, and all four posegen CUDA sanitizer checks pass. The DSF
variants were reverted; their register/timing/output evidence is included so
lower register counts are not mistaken for established acceleration.

## CUDA simulation constraint foundation

Build and run the optional frozen 3D SubADMM benchmark:

```sh
cmake --build build-cuda --target stacking-core-cuda-simulation-benchmark -j 6
build-cuda/test/cuda/stacking-core-cuda-simulation-benchmark
build-cuda/test/cuda/stacking-core-cuda-simulation-benchmark --dense
ctest --test-dir build-cuda -R cuda-simulation --output-on-failure
```

It compares 32/128/512/2048 independent contact graphs on GPU, serial CPU and twelve
reused CPU workers. One warmup precedes three measured cold solves. GPU times
include packing and transfers; fixture/workspace construction is excluded.
Collision, integration, warm contact matching and complete rollouts are outside
this benchmark. The [initial report](results/cuda-simulation-constraints.json)
records medians, CPU velocity differences, capacities, resources and validation.
That initial implementation was slower than twelve CPU workers. The
[optimization report](results/cuda-simulation-optimization.json) records the
subsequent tiled layout, compact transfers, and cooperative gather measurements;
the retained version beats twelve workers for both measured 512/2048 workloads.
`--dense` repeats each chain link eight times (32/64/128 contacts per graph).
Both workloads use 4/8/16 bodies and are synthetic frozen graphs. The executable
prints all three timed GPU samples and a fingerprint of explicit GPU result
fields to compare numerical behavior across implementation trials. Smaller
batches can still favor CPU workers; these timings exclude full simulation.

## CUDA scene rollouts

```sh
cmake --build build-cuda --target stacking-core-python stacking-core-cuda-simulator-test -j 6
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 python benchmarks/cuda_rollouts.py
ctest --test-dir build-cuda -R 'cuda-simulator|cuda-simulation-bindings' --output-on-failure
```

The [rollout report](results/cuda-simulation-rollouts.json) measures full 3D/4D
simulation of 32/128/512 independent two-stone scenes for 100 timesteps. GPU
timing includes per-call allocations, host staging, transfers, collision,
dynamics, constraint solves, integration and final snapshot construction.
CPU timing uses twelve reused workers and one simulator per scene; warm state
is cleared before each run. Both exclude initial scene/solver construction.
One warmup precedes three timed samples. The report includes final state errors
and unconverged GPU timestep counts. CPU convergence counts cover only final
steps. These are synthetic six-node ellipsoids (sharpness 2), without application
action filters or acceptance policy; they are not excavator validation results.
The earlier frozen-graph reports predate the 4D-capable internal tile layout.

## Recorded twenty-two-stone simulation

```sh
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 python benchmarks/cuda_simulation_apps.py \
  --batches 32 128 512 --steps 100 \
  --output /tmp/cuda-simulation-recorded22.json
```

The [recorded-scene simulation report](results/cuda-simulation-recorded22.json)
uses the saved checkpoint poses and current stacking-apps excavator assets:
22 dynamic stones, one static plane, 56 DSF components and 1,543 potential
geometry pairs. Components have 12–48 nodes and sharpness 6–20. The test keeps
asset values unchanged and uses the excavator structural solver profile for
both dimensions, changing only the contact model. Each scene runs 100 steps of
0.01 s, starting with zero motion. Batch slots independently repeat the same
initial scene; they do not represent different MCTS branches.

GPU timings include full native simulation and transfers; CPU uses twelve
reused workers. Initial model/solver creation is excluded, one warmup precedes
three measured runs, and no early-stop or acceptance policy is applied. The
report preserves asset/profile/binary hashes, raw samples, convergence counts,
contact counts, final-state errors and displacement from the initial scene.
The historical `simulation_settled` marker in the fixture does not establish
stability under today's assets, profiles and all-dynamic roles.

This test exposed a simulation broad-phase defect: geometry-local bounds were
transformed by the body pose without the local geometry transform. Correcting
that transform restored all three missing first-step contacts (79 → 82,
matching CPU). A native regression now covers offset component frames against
both planes and other DSFs, including reversed body ordering. This correction
does not change the solver tolerances or the asset sharpness.

An untimed [trajectory diagnostic](results/cuda-simulation-recorded22-trace.json)
compares checkpoints at 1, 10, 100 and 400 steps, and counts every CPU solve:

```sh
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 python benchmarks/cuda_simulation_trace.py \
  --output /tmp/cuda-simulation-recorded22-trace.json
```

At 100 steps, CPU and GPU each have two unconverged steps for 3D and one for 4D.
Maximum position differences are 0.293 mm (3D) and 0.223 mm (4D), unchanged
across measured batch sizes. Before the separation fix, the attempted 400-step GPU rollout failed
with `geometry_failure` at step 139 (3D) and step 331 (4D). Last successful
poses and phase progress are preserved in the diagnostic report. CPU reaches
400 steps, with maximum displacement over 4 m in both models. These results
did not qualify a stable stack or reliable four-second GPU rollout completion.
The original report is retained as a baseline for the diagnosis and fix below.

The [query diagnosis](results/cuda-simulation-geometry-diagnosis.json) now isolates
both failures. These are finite, far-separated DSF pairs involving stones 40
and 47, rejected because direction convergence is checked before separation:

| Model / failed step | DSF components (stone:component) | GPU residual | CPU gap (m) |
| --- | --- | ---: | ---: |
| 3D / 139 | 40:1 – 47:2 | 1.09205e-6 | 0.277127839 |
| 4D / 331 | 40:2 – 47:2 | 1.11471e-6 | 0.792687762 |

Both queries report `success` for finite evaluation and `iteration_limit` for
direction termination. The required residual is 1e-6; increasing the diagnostic
iteration cap from 50 to 200 or 1,000 leaves the exact-device-pose result
unchanged. CPU default direction searches reach residuals below 6e-10, and
CPU/GPU gaps differ by less than 7e-8 m. CPU support evaluations at the GPU
normals confirm projected separation far above the 0.01 m contact margin.
These are FP32-sensitive search plateaus on pairs that need no contact factor,
not SubADMM failures or evidence of missing physical contact.

```sh
cmake --build build-cuda --target stacking-core-python stacking-core-cuda-contact-diagnosis -j 6
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 python benchmarks/cuda_simulation_diagnose.py \
  --output /tmp/cuda-simulation-geometry-diagnosis.json
# Isolated replay needs no stacking-apps checkout:
build-cuda/test/cuda/stacking-core-cuda-contact-diagnosis benchmarks/data/simulation-failed-pair-3d.txt
build-cuda/test/cuda/stacking-core-cuda-contact-diagnosis benchmarks/data/simulation-failed-pair-4d.txt
```

The pair fixtures contain original DSF nodes, sharpness and epsilon, canonical
body poses, then the two exact FP32 device poses. The native diagnostic bypasses
host pose normalization only when that trailing pose record is present. This
matters: replaying the 4D case after a normalized snapshot round trip converges
in 15 iterations, whereas exact device replay reproduces its 50-iteration
failure. The report includes both replays and hashes; no production tolerance
or collision-acceptance rule was changed during diagnosis.

The simulator now checks nonconverged queries for projected support separation
`dot(point_second - point_first, normal) / norm(normal)` before rejecting them.
The FP32 allowance is `64 * FLT_EPSILON` times the sum of the margin magnitude,
world witness magnitudes, body/local translations and local geometry bounds.
This includes input scales that could be hidden by cancellation in world
coordinates. Finite, safely separated pairs clear their warm contact state;
possible contacts still require the original direction convergence. Invalid
queries still fail. Converged queries use the existing path. No tolerances,
iteration caps, precision settings or CPU fallback policies changed.

The [post-fix trajectory report](results/cuda-simulation-separation.json) records
both 400-step rollouts completing. Maximum CPU/GPU position differences are:

| Step | 3D | 4D |
| --- | ---: | ---: |
| 100 | 0.293 mm | 0.223 mm |
| 400 | 0.318 m | 1.457 m |

All reported error metrics at step 100 are identical to the baseline. GPU poses
are also exactly equal to the saved pre-fix last successful poses at steps 138
(3D) and 330 (4D). At step 330 the 4D maximum position difference is already
0.567 m, so the long-horizon disagreement predates this correction. Both CPU
and GPU move stones more than 4 m during this collapsing trajectory. Completion
does not establish long-horizon accuracy or application acceptance parity.

```sh
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 python benchmarks/cuda_simulation_trace.py \
  --checkpoints 1 10 100 138 139 200 300 330 331 400 \
  --output /tmp/cuda-simulation-separation-trace.json
```

Regression coverage includes the recorded separated pair, the same pair with
an enlarged margin that must still fail convergence, tangential witness error,
near-margin rounding, large input scales, invalid results, and mixed-batch
failure isolation. Eight selected CUDA-build tests and five CPU-build tests
pass; memcheck, racecheck, initcheck and synccheck report no errors. Monolithic
400-step runs also complete for all slots at batch sizes 1 and 32 in both
models, with the same final error metrics as the continued-phase trace. These
single cold runs validate completion; they are not a new throughput benchmark.
The query diagnostic script now records successful rollout
completion as well as any remaining failures; isolated fixtures still reproduce
the original query plateaus independently of simulation filtering.

Pre-fix measured medians for 100 steps per scene on the RTX 5060 Ti and Ryzen 9 9900X:

| Contacts | Scenes | GPU (s) | CPU, 12 workers (s) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 3D | 32 | 0.933 | 2.245 | 2.41× |
| 3D | 128 | 2.022 | 8.436 | 4.17× |
| 3D | 512 | 6.364 | 33.287 | 5.23× |
| 4D | 32 | 1.074 | 2.707 | 2.52× |
| 4D | 128 | 2.244 | 10.111 | 4.51× |
| 4D | 512 | 6.915 | 39.774 | 5.75× |

The subsequent [simulation profile](results/cuda-simulation-profile.json) checks
the separation-fixed implementation at 32 and 512 scenes, 100 steps per scene.
Two consecutive calls reuse each simulator; every scene completes. Nsight
Systems times for the second call are diagnostic, not a new throughput claim:

| Model / scenes | Wall time | DSF queries | SubADMM | Graph assembly |
| --- | ---: | ---: | ---: | ---: |
| 3D / 32 | 0.933 s | 19.5% | 68.4% | 8.8% |
| 4D / 32 | 1.067 s | 17.1% | 71.7% | 8.1% |
| 3D / 512 | 6.373 s | 46.5% | 42.5% | 2.7% |
| 4D / 512 | 6.918 s | 42.2% | 46.9% | 2.6% |

Percentages are of summed kernel time. Kernels account for more than 99% of
these wall times. The large `cudaMemcpyAsync` API total includes waiting for
queued computation; actual device copy time is only 17.4 ms across all eight
calls, so it must not be interpreted as a PCIe bandwidth bottleneck.

The next experiments should target a simulation-only DSF query specialization
that omits unused final pose derivatives, active-query compaction, SubADMM
gathers/triangular solves, then cooperative graph assembly. Directional search
still needs support derivatives; those cannot simply be removed. Assembly
currently uses one thread per scene, while collision queries launch across all
1,543 potential pair slots per scene, including inactive slots. Posegen already
provides queue and ordered assembly patterns to reuse. Keep independent scene
convergence and stable contact identities during these experiments.

Per-call buffer reuse and CUDA Graphs remain possible, but the measured host
and launch costs make them lower priorities for this workload. Heterogeneous
MCTS branches and early-termination stragglers require a separate profile.
The report retains the profiling script, command, source hashes, API/kernel
summaries and compiled resource usage. No acceleration changes were made in
this review.

### CUDA simulation acceleration

The [sequential acceleration report](results/cuda-simulation-acceleration.json)
records four retained changes following that profile:

1. A geometry-only DSF query specialization keeps the existing support and
   direction search, omitting the final implicit pose-derivative calculation.
   Private simulation query results shrink from 588 to 64 bytes. Public query
   and posegen derivative behavior is preserved; simulation failure diagnostics
   contain geometry fields, with unevaluated derivative fields left zero.
2. Broad-phase survivors enter compact per-scene query queues. Queue order may
   vary, but each result stays in its original pair slot. Stopped scenes reset
   their queues on every timestep. No host count download is needed.
3. SubADMM uses four groups of lanes to gather momentum-residual contributions
   for bodies with more than four incidences. Subtraction remains in the same
   incidence order. The equations, convergence checks and beta policy are unchanged.
4. Contact selection and Jacobian assembly use a 128-thread block per scene.
   Scans preserve pair/contact order and identify the earliest geometry/capacity
   failure. Integer body counts and ordered incidence gathers preserve subsequent
   floating-point summation order. No floating-point atomic scatter is introduced.

Recorded22 has 1,543 potential pairs per scene. At batch 512 the compact result
layout saves about 395 MiB; queue indices consume about 3 MiB of that saving.
The specialized query kernel uses 113 registers versus 139 for the general
contact kernel, with zero reported stack/local allocation. This resource count
alone is not a measurement of occupancy or achieved speedup.

On the RTX 5060 Ti, with 100 steps per scene:

| Model | Scenes | Baseline warm call | Final warm median | Time reduction |
| --- | ---: | ---: | ---: | ---: |
| 3D | 32 | 0.931 s | 0.807 s | 13.3% |
| 4D | 32 | 1.069 s | 0.916 s | 14.3% |
| 3D | 512 | 6.345 s | 4.784 s | 24.6% |
| 4D | 512 | 6.879 s | 5.308 s | 22.8% |

The baseline and each incremental experiment have one cold and one warm call;
the final confirmation has one cold and three warm calls. Raw samples are
retained. Timings include native packing, allocation, transfers, all timesteps
and result construction; state fingerprinting occurs afterward. These are
identical copies of the recorded scene, not heterogeneous MCTS throughput.

All incremental and final fingerprints match the baseline for the captured
poses, linear/angular velocities, contact counts, rollout status, iteration counts
and residuals. This demonstrates preservation of those GPU outputs on this
workload, not CPU/GPU long-horizon agreement. Native regressions additionally
cover 12/33/64-node specialized queries with sharpness below 25, multi-tile
22-stone assembly, mixed 3D/4D jobs, reordering, different phase lengths and
capacity-failure isolation.

All 47 CUDA-build tests and five selected CPU-build tests pass. The simulator
passes memcheck, racecheck, initcheck and synccheck; the geometry test also
passes memcheck and synccheck. Both 400-step recorded rollouts complete with
final GPU poses exactly matching the pre-optimization report. A final Nsight
trace attributes the batch-512 collision-query reduction to roughly 2.9 s →
1.5–1.6 s, and graph assembly to roughly 0.17–0.18 s → 0.07–0.08 s. Separate
profile runs are diagnostic; the unprofiled wall-time samples remain the
end-to-end comparison.

```sh
PYTHONPATH=build-cuda/python OPENBLAS_NUM_THREADS=1 python benchmarks/cuda_simulation_acceleration.py \
  --batches 32 512 --steps 100 --repeats 4 --output /tmp/cuda-simulation-acceleration.json
```

# Grasp sampling workloads

`grasp_workload.py` freezes the post-shuffle seeds of every `sample_grasps`
pass in stacking-apps placement plans, so replays refine identical seeds with
`max_candidates` disabled. Two corpora are checked in:

| Corpus | Source | Passes | Seeds per pass | Seeds |
|---|---|---:|---:|---:|
| [`grasp-tabletop.json.gz`](data/grasp-tabletop.json.gz) | 16 tabletop placement plans | 16 | 30 | 480 |
| [`grasp-excavator.json.gz`](data/grasp-excavator.json.gz) | legacy sessions 260707_1, 260624_2, 260611_1 | 36 | 79-120 | 4,157 |

```bash
PYTHONPATH=build/python python benchmarks/grasp_workload.py replay \
  --input benchmarks/data/grasp-excavator.json.gz --workers 20 \
  --output benchmarks/results/<new>.json
PYTHONPATH=build-cuda/python python benchmarks/cuda_grasp_refine.py \
  --input benchmarks/data/grasp-excavator.json.gz \
  --output benchmarks/results/<new>.json
```

Replays check every refined candidate bit for bit against the frozen
references. Measured on the Ryzen 9 9900X with 20 workers (the apps' count) and
an RTX 5060 Ti; median of three runs after a warmup.

## CPU refinement

| Corpus | Step 1 | Step 2: exact culling and force reuse | Speedup |
|---|---:|---:|---:|
| tabletop | 53.4 s | 12.2 s | 4.4x |
| excavator | 760.4 s | 156.1 s | 4.9x |

Step 2 is bitwise identical to Step 1 on both corpora. Records:
[`grasp-tabletop-step1.json`](results/grasp-tabletop-step1.json),
[`grasp-tabletop-step2.json`](results/grasp-tabletop-step2.json),
[`grasp-excavator-step1.json`](results/grasp-excavator-step1.json),
[`grasp-excavator-step2.json`](results/grasp-excavator-step2.json).

## GPU lockstep refinement

`cuda_grasp_refine.py` refines every pass four ways: CPU `penalty_newton`
(the reference), CPU `cone_admm` (the GPU algorithm in FP64), and
`CudaGraspRefiner` (`cone_admm` in FP32 on the device, with each final grasp
evaluated on the CPU in FP64), once with one pass per call and once with
consecutive passes batched into calls of at most 1,000 seeds
(`--batch-lanes`). GPU time includes setup, upload and that FP64 evaluation.
Batching changes no outcome; the script checks this.

| Corpus | CPU Newton | CPU cone_admm | GPU per pass | GPU batched | Batched vs cone_admm | Batched vs Newton |
|---|---:|---:|---:|---:|---:|---:|
| tabletop | 12.26 s | 13.03 s | 13.81 s | 4.33 s | 3.01x | 2.83x |
| excavator | 155.41 s | 127.50 s | 85.78 s | 44.98 s | 2.83x | 3.45x |

Tabletop runs as one call of 480 seeds; excavator as five calls of 343 to 960
seeds, each running until its slowest lane finishes (3,192 to 3,672 rounds).

Quality against CPU `cone_admm`, seed by seed and by each pass's best feasible
grasp (the one `sample_grasps` ranks first):

| Corpus | Feasible: Newton / cone_admm / GPU | Feasibility disagreements | Same final grasp | Best-score gap p50 [min, max] |
|---|---|---:|---:|---|
| tabletop | 480 / 478 / 478 | 0 | 167 of 478 | +0.001 [-0.15, +0.06] |
| excavator | 3,073 / 3,078 / 3,072 | 102 of 4,157 | 643 of 3,024 | +0.0006 [-0.25, +0.31] |

The grasp problem is multimodal: CPU `cone_admm` and Newton also end at
different grasps (20 of 2,985 identical on excavator, 181 feasibility
disagreements, best-score gaps in [-0.41, +9.1]). FP32 differences are smaller
than that solver change, and feasible scores keep the CPU distribution
(excavator mean 5.93 on the GPU, 5.92 for CPU `cone_admm`).

Where GPU time goes, from Nsight Systems on the first excavator pass (120
lanes, 3,688 lockstep rounds, 2.45 s on the device): a round costs about
300-400 us whether 120 lanes or a few stragglers remain, because the slowest
contact query (42% of kernel time) and the slowest ADMM job (34%) set each
kernel's length. Rare rounds reach 1-2 ms when one force solve runs to its
iteration limit. The pass runs until its slowest lane finishes: 2,884 rounds
at the median pass while the median lane needs 471 iterations. Larger batches
therefore cost little extra per round: repeating the first pass's seeds, 960
lanes cost 2.85x the round time of 120. Batching different passes gains less
(2.2x on eight excavator passes), because a batch runs to the slowest lane of
all its passes.

Records: [`cuda-grasp-refine-tabletop.json`](results/cuda-grasp-refine-tabletop.json),
[`cuda-grasp-refine-excavator.json`](results/cuda-grasp-refine-excavator.json).

After the latency work of GPU mode (batched ADMM reductions with a stop for
FP32-stalled solves, warm-started separated contact queries, and culling
bounds computed once per batch and hand geometry; see
[the design notes](../docs/gpu-design.md#latency-work)), the same runs give:

| Corpus | CPU Newton | CPU cone_admm | GPU per pass | GPU batched | Batched vs cone_admm | Batched vs Newton |
|---|---:|---:|---:|---:|---:|---:|
| tabletop | 12.26 s | 13.02 s | 9.85 s | 2.30 s | 5.66x | 5.33x |
| excavator | 156.22 s | 126.85 s | 46.08 s | 21.71 s | 5.84x | 7.20x |

Feasible counts stay at 479 (tabletop) and 3,074 (excavator) against CPU
`cone_admm`'s 478 and 3,078, with the same 102 excavator feasibility
disagreements. Records:
[`cuda-grasp-refine-tabletop-phase-c.json`](results/cuda-grasp-refine-tabletop-phase-c.json),
[`cuda-grasp-refine-excavator-phase-c.json`](results/cuda-grasp-refine-excavator-phase-c.json).

# Motion planning workloads

`motion_workload.py` freezes every motion call that `solve_pick_place` makes
for stacking-apps placement plans, through the opt-in `MotionTrace`: rejected
grasp candidates, approach-scale retries and regrasp legs included, each with
its planner, candidate, handoff pose, scale and stage. The excavator capture
mirrors the app's handoff-position retries. References come from replaying
the frozen inputs (rebuilding a pose renormalizes its quaternion, so 136 of
1,426 tabletop and 186 of 3,578 excavator calls differ from the live run in
the last bits; statuses and iteration counts do not).

| Corpus | Source | Requests | Motion calls |
|---|---|---:|---:|
| [`motion-tabletop.json.gz`](data/motion-tabletop.json.gz) | the 16 tabletop plans of the grasp corpus | 16 | 1,426 |
| [`motion-excavator.json.gz`](data/motion-excavator.json.gz) | sessions 260707_1, 260624_2, 260611_1 | 17 | 3,578 |

```bash
PYTHONPATH=build-cuda/python python benchmarks/motion_workload.py replay \
  --input benchmarks/data/motion-tabletop.json.gz --workers 1 20 \
  --output benchmarks/results/<new>.json
```

Replay runs each request's planner invocations in order, a planner
invocation's candidate chains on the worker threads, and each chain in order,
as `solve_pick_place` does, then checks every call bit for bit. Median of
three runs after a warmup on the Ryzen 9 9900X.

| Corpus | Step 1, 20 workers | Step 2, 20 workers | Speedup | Step 2, 1 worker |
|---|---:|---:|---:|---:|
| tabletop | 270.1 s | 19.7 s | 13.7x | 63.1 s |
| excavator | 181.4 s | 12.0 s | 15.1x | 52.6 s |

Step 1 spent 98.3% (tabletop) and 96.6% (excavator) of motion time in
collision terms: every robot geometry against every obstacle geometry at
every sample of every path evaluation, about 1,200 narrow-phase pairs per
tabletop evaluation, with a new scene snapshot per sample. Step 2 is bitwise
identical on both corpora:

- Exact culling. A geometry pair is skipped when its bounds prove it farther
  than both its clearance margin and its feasibility margin, and only if its
  (sample, entity pair) key has a zero multiplier; it then adds exactly zero
  to the penalty, the PHR term and the multiplier update. Keys with a
  positive multiplier are kept, because their PHR term holds the constant
  -lambda^2 / (2 beta). The test runs in every evaluation, so the objective a
  line search sees does not change within an ALM round. 97.5% of pairs are
  culled on both corpora.
- The narrow phase runs on body instances instead of a per-sample snapshot.

After Step 2, collision takes 68% of tabletop and 57% of excavator time; IK
during grasped path initialization takes 26% of tabletop time and forward
kinematics 35% of excavator time. 20 workers give only 3.2x and 4.4x over one:
candidate chains and the regrasp handoff loop are sequential. Records:
[`motion-tabletop-step1.json`](results/motion-tabletop-step1.json),
[`motion-tabletop-step2.json`](results/motion-tabletop-step2.json),
[`motion-excavator-step1.json`](results/motion-excavator-step1.json),
[`motion-excavator-step2.json`](results/motion-excavator-step2.json).

## GPU motion replay

`replay-gpu` solves the same frozen calls with `CudaMotionSolver`: each
planner invocation batches the k-th call of all its candidate chains, as the
batched direct and regrasp algorithms batch a stage, and statuses are compared
with the CPU references (FP32 paths are not bitwise). Median of three runs
after a warmup, on an idle GPU.

```bash
PYTHONPATH=build-cuda/python python benchmarks/motion_workload.py replay-gpu \
  --input benchmarks/data/motion-tabletop.json.gz --output benchmarks/results/<new>.json
```

| Corpus | CPU, 20 workers | GPU | Both feasible | Both infeasible | CPU only | GPU only | Fallback segments |
|---|---:|---:|---:|---:|---:|---:|---:|
| tabletop | 19.7 s | 13.1 s | 1,161 | 264 | 0 | 1 | 0 |
| excavator | 12.0 s | 22.0 s | 2,704 | 830 | 11 | 33 | 0 |

The replay keeps the CPU algorithm's dependencies: every approach-scale retry
and every regrasp handoff pose is its own dependent step, so excavator
batches stay small (417 batches of 600 rounds on average) and the GPU loses to
20 CPU workers. The batched GPU-mode algorithms remove those dependencies by
speculating scales and admitting handoff poses together; their end-to-end
effect is measured in [GPU-mode pick and place](#gpu-mode-pick-and-place).
Records: [`motion-tabletop-gpu.json`](results/motion-tabletop-gpu.json),
[`motion-excavator-gpu.json`](results/motion-excavator-gpu.json).

# GPU-mode pick and place

`cuda_pick_place.py` solves stacking-apps placement plans with
`solve_pick_place` in CPU mode and in GPU mode (`configure_cuda_pick_place`),
each with the app's configuration unchanged. Grasp sampling shuffles its seeds
in both modes, so plans are compared by outcome and time, not bit for bit.
One run per plan and mode, on an idle GPU; excavator plans generated from
legacy sessions 260611_1 and 260707_1 (two steps each).

```bash
PYTHONPATH=build-cuda/python python benchmarks/cuda_pick_place.py --platform excavator \
  --stack <plan>.stack --limit 2 --output benchmarks/results/<new>.json
```

| Plan, step | CPU | GPU | Speedup | CPU: grasp generation (recovery IK) / simulation / motion | GPU: grasp generation (recovery IK) / simulation / motion |
|---|---:|---:|---:|---|---|
| 260611_1, 1 | 12.3 s | 1.8 s | 6.8x | 6.7 (3.6) / 5.2 / 0.4 s | 1.4 (0.0) / 0.2 / 0.3 s |
| 260611_1, 2 (direct fails, regrasp) | 210.6 s | 40.3 s | 5.2x | 115.9 (77.4) / 5.9 / 88.8 s | 20.0 (8.6) / 1.4 / 18.9 s |
| 260707_1, 1 | 4.7 s | 1.7 s | 2.7x | 3.4 (0.0) / 1.2 / 0.1 s | 1.2 (0.0) / 0.2 / 0.4 s |
| 260707_1, 2 | 11.1 s | 3.6 s | 3.1x | 7.5 (4.8) / 3.5 / 0.1 s | 2.5 (1.0) / 0.7 / 0.4 s |

Every plan succeeds in both modes. In 260611_1's second step direct planning
fails and regrasp runs: the GPU's speculative regrasp tries 516 legs (the
CPU 156) and still finishes 5.2x sooner. Remaining GPU time there is grasp
sampling and recovery batches (20.0 s) and regrasp motion batches (18.9 s).
Record: [`cuda-pick-place-excavator.json`](results/cuda-pick-place-excavator.json).

