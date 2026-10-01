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
