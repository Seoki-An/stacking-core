"""Lockstep GPU grasp refinement against the CPU on a frozen grasp corpus.

Every pass refines its frozen seeds, with max_candidates disabled, four ways:
  cpu-newton   refine_grasp_seeds with penalty_newton, the corpus reference
  cpu-admm     refine_grasp_seeds with cone_admm: the GPU algorithm in FP64
  gpu          CudaGraspRefiner, cone_admm in FP32 on the device, one pass per
               call; each final grasp is evaluated on the CPU in FP64
  gpu-batched  the same, with consecutive passes batched into one call of at
               most --batch-lanes seeds; its outcomes must equal gpu's
CPU modes use the captured worker count. Quality compares each seed's outcome
with cpu-admm, and each pass's best feasible grasp, which sample_grasps ranks
first. Run with PYTHONPATH=build-cuda/python.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import platform
import statistics
import tempfile
import time

import numpy as np
import stacking_core as core

import grasp_workload as workload
from posegen_workload import distribution, fingerprint, native_identity, read_json, write_json

# Two outcomes are the same grasp within these distances.
SAME_POSITION = 1e-3
SAME_ANGLE = 1e-2
SAME_OPENING = 1e-3


def outcome(candidate):
    if candidate is None:
        return None
    pose = np.asarray(candidate.grasp.frame_from_grasp, dtype=float)
    return {'feasible': not candidate.failure.code, 'score': candidate.score,
            'pose': pose.tolist(), 'opening': candidate.grasp.opening,
            'iters': candidate.solver.iters}


def run_cpu(prepared, generation, workers):
    passes, begin = [], time.perf_counter()
    for problem, seeds, config in prepared['passes']:
        config.worker_count = workers
        start = time.perf_counter()
        candidates = core.refine_grasp_seeds(problem, seeds, config, generation)
        passes.append({'seconds': time.perf_counter() - start,
                       'outcomes': [outcome(c) for c in candidates]})
    return time.perf_counter() - begin, passes


def batches(prepared, lanes):
    """Consecutive passes, grouped while their seeds fit in lanes."""
    groups, count = [], lanes
    for index, (_, seeds, _) in enumerate(prepared['passes']):
        if count + len(seeds) > lanes:
            groups.append([])
            count = 0
        groups[-1].append(index)
        count += len(seeds)
    return groups


def run_gpu(prepared, generation, refiner, groups):
    """One refine call per group; a pass's seconds are its group's."""
    passes, begin = [None] * len(prepared['passes']), time.perf_counter()
    for group in groups:
        items = [core.CudaGraspRefinementItem(prepared['passes'][i][0],
                                              [s.grasp for s in prepared['passes'][i][1]])
                 for i in group]
        start = time.perf_counter()
        results, profile = refiner.refine_profiled(items, generation)
        seconds = time.perf_counter() - start
        for i, item_results in zip(group, results):
            passes[i] = {'seconds': seconds, 'batch': group,
                         'outcomes': [outcome(r.candidates[0] if r.candidates else None)
                                      for r in item_results],
                         'rounds': profile.rounds, 'setup_seconds': profile.setup_seconds,
                         'device_seconds': profile.device_seconds,
                         'validation_seconds': profile.validation_seconds}
    return time.perf_counter() - begin, passes


def timed(run, repeats):
    run()  # warm caches, the CUDA context and the model cache
    samples = [run() for _ in range(repeats)]
    walls = [wall for wall, _ in samples]
    passes = samples[-1][1]
    for index, row in enumerate(passes):
        row['seconds'] = statistics.median(s[1][index]['seconds'] for s in samples)
    return {'wall_seconds': distribution(walls), 'samples': walls, 'passes': passes}


def angle(a, b):
    qa, qb = np.asarray(a[3:]), np.asarray(b[3:])
    dot = abs(qa @ qb) / (np.linalg.norm(qa) * np.linalg.norm(qb))
    return float(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))


def same(a, b):
    return bool(np.linalg.norm(np.asarray(a['pose'][:3]) - np.asarray(b['pose'][:3])) < SAME_POSITION
            and angle(a['pose'], b['pose']) < SAME_ANGLE
            and abs(a['opening'] - b['opening']) < SAME_OPENING)


def best(outcomes):
    feasible = [o for o in outcomes if o is not None and o['feasible']]
    return max(feasible, key=lambda o: o['score'], default=None)


def compare(mode, reference):
    """Per-seed and per-pass agreement of mode with reference."""
    counts = dict(both=0, reference_only=0, mode_only=0, neither=0, same_grasp=0)
    score_gaps, best_gaps, best_same, passes = [], [], 0, 0
    for a, b in zip(mode['passes'], reference['passes']):
        for x, y in zip(a['outcomes'], b['outcomes']):
            fx, fy = x is not None and x['feasible'], y is not None and y['feasible']
            key = 'both' if fx and fy else 'mode_only' if fx else 'reference_only' if fy else 'neither'
            counts[key] += 1
            if fx and fy and same(x, y):
                counts['same_grasp'] += 1
                score_gaps.append(x['score'] - y['score'])
        x, y = best(a['outcomes']), best(b['outcomes'])
        if y is not None:
            passes += 1
            # None: the mode found no feasible grasp in a pass where the reference did.
            best_gaps.append(None if x is None else x['score'] - y['score'])
            best_same += x is not None and same(x, y)
    finite = [g for g in best_gaps if g is not None]
    return {'seeds': counts,
            'score_gap_on_same_grasp': distribution(score_gaps) if score_gaps else None,
            'passes_with_reference_best': passes,
            'best_is_same_grasp': best_same,
            'best_score_gap': distribution(finite) if finite else None,
            'passes_without_feasible_grasp': len(best_gaps) - len(finite),
            'best_score_gap_per_pass': best_gaps}


def summary(mode):
    outcomes = [o for p in mode['passes'] for o in p['outcomes']]
    feasible = [o for o in outcomes if o is not None and o['feasible']]
    return {'feasible_seeds': len(feasible),
            'iters_per_seed': distribution([o['iters'] for o in outcomes if o is not None]),
            'best_scores': [None if best(p['outcomes']) is None else best(p['outcomes'])['score']
                            for p in mode['passes']]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--batch-lanes', type=int, default=1000,
                        help='Most seeds per gpu-batched call; a larger pass runs alone')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.repeats <= 0 or args.batch_lanes <= 0:
        parser.error('repeats and batch lanes must be positive')
    if args.output.exists():
        parser.error('output already exists; choose a new path')
    data = read_json(args.input)
    workers = data['sampling']['worker_count']
    newton = workload.restore(core.GraspGenerationConfig(), data['generation'])
    admm = workload.restore(core.GraspGenerationConfig(), data['generation'])
    force = admm.force
    force.solver = core.GraspForceSolver.CONE_ADMM
    admm.force = force
    refiner = core.CudaGraspRefiner(args.device)
    with tempfile.TemporaryDirectory() as directory:
        prepared = workload.prepare(data, Path(directory))
        single = [[i] for i in range(len(prepared['passes']))]
        prepared_seeds = [seeds for _, seeds, _ in prepared['passes']]
        grouped = batches(prepared, args.batch_lanes)
        modes = {
            'cpu-newton': timed(lambda: run_cpu(prepared, newton, workers), args.repeats),
            'cpu-admm': timed(lambda: run_cpu(prepared, admm, workers), args.repeats),
            'gpu': timed(lambda: run_gpu(prepared, admm, refiner, single), args.repeats),
            'gpu-batched': timed(lambda: run_gpu(prepared, admm, refiner, grouped),
                                 args.repeats),
        }
    # The Newton replay reproduces the frozen references.
    for spec, row in zip(data['passes'], modes['cpu-newton']['passes']):
        reference = [None if c is None else not c['failure']['code'] for c in spec['reference']]
        if reference != [None if o is None else o['feasible'] for o in row['outcomes']]:
            raise AssertionError('cpu-newton no longer reproduces the corpus references')
    # Lanes are independent, so batching passes must change no outcome.
    for a, b in zip(modes['gpu']['passes'], modes['gpu-batched']['passes']):
        if a['outcomes'] != b['outcomes']:
            raise AssertionError('gpu-batched outcomes differ from gpu')
    gpu = modes['gpu']['passes']
    group_rows = [modes['gpu-batched']['passes'][g[0]] for g in grouped]
    report = {
        'schema': 1, 'workload': args.input.name,
        'workload_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
        'source': fingerprint(workload.ROOT), 'native': native_identity(),
        'platform': platform.platform(), 'cuda_devices': core.cuda_capabilities()['devices'],
        'cpu_workers': workers, 'repeats': args.repeats, 'batch_lanes': args.batch_lanes,
        'batches': [{'passes': g, 'seeds': sum(len(prepared_seeds[i]) for i in g),
                     'rounds': r['rounds'], 'seconds': r['seconds'],
                     'device_seconds': r['device_seconds']}
                    for g, r in zip(grouped, group_rows)],
        'passes': len(data['passes']), 'seeds': sum(len(p['seeds']) for p in data['passes']),
        'timing_scope': 'Prepared frozen seeds, every pass in order, max_candidates disabled. '
                        'GPU time includes pass setup, upload, the device solve and the FP64 '
                        'CPU evaluation of every final grasp. One warmup run per mode.',
        'wall_seconds': {name: mode['wall_seconds'] for name, mode in modes.items()},
        'speedup_vs_cpu_admm': modes['cpu-admm']['wall_seconds']['p50'] /
                               modes['gpu']['wall_seconds']['p50'],
        'speedup_vs_cpu_newton': modes['cpu-newton']['wall_seconds']['p50'] /
                                 modes['gpu']['wall_seconds']['p50'],
        'batched_speedup_vs_cpu_admm': modes['cpu-admm']['wall_seconds']['p50'] /
                                       modes['gpu-batched']['wall_seconds']['p50'],
        'batched_speedup_vs_cpu_newton': modes['cpu-newton']['wall_seconds']['p50'] /
                                         modes['gpu-batched']['wall_seconds']['p50'],
        'gpu_split_seconds': {key: sum(p[key] for p in gpu) for key in (
            'setup_seconds', 'device_seconds', 'validation_seconds')},
        'gpu_rounds_per_pass': distribution([p['rounds'] for p in gpu]),
        'summary': {name: summary(mode) for name, mode in modes.items()},
        'gpu_vs_cpu_admm': compare(modes['gpu'], modes['cpu-admm']),
        'cpu_admm_vs_cpu_newton': compare(modes['cpu-admm'], modes['cpu-newton']),
        'modes': modes,
    }
    write_json(args.output, report)
    print({'workload': args.input.name,
           'wall_seconds': {k: round(v['p50'], 3) for k, v in report['wall_seconds'].items()},
           'speedup_vs_cpu_admm': round(report['speedup_vs_cpu_admm'], 2),
           'batched_speedup_vs_cpu_admm': round(report['batched_speedup_vs_cpu_admm'], 2),
           'gpu_split_seconds': report['gpu_split_seconds'],
           'feasible': {k: v['feasible_seeds'] for k, v in report['summary'].items()},
           'gpu_vs_cpu_admm': {k: report['gpu_vs_cpu_admm'][k] for k in (
               'seeds', 'best_is_same_grasp', 'passes_with_reference_best')}})


if __name__ == '__main__':
    main()
