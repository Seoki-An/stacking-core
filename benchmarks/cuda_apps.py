"""Measure live stacking-apps GPU-only continuation and CPU reference solves.

Uses real assets/profiles without changing sharpness or solver tolerances.
Replay freezes proposals from a CPU search; search mode runs independent trees
with the same budgets/seeds. Throughput samples a fixed proposal stream for
capacity comparisons. No robot or online execution is involved.
Frontier replay uses recorded mixed-node submissions, preserving their boundaries
by default; pooling them is an offline throughput experiment.
"""
import argparse
import cProfile
import ctypes
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, replace
import hashlib
import json
import os
import pstats
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import stacking_core as core
import posegen_workload as workload


class HostTimers:
    """Nested wall timers for the serialized CUDA adapter, not worker threads."""

    def __init__(self):
        self.patches = ExitStack()
        self.reset()

    def reset(self):
        self.rows = {}
        self.stack = []

    def wrap(self, owner, method, label):
        original = getattr(owner, method)

        def timed(*args, **kwargs):
            children = [0.]
            self.stack.append(children)
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - start
                self.stack.pop()
                if self.stack:
                    self.stack[-1][0] += elapsed
                row = self.rows.setdefault(label, {'calls': 0, 'inclusive_seconds': 0.,
                                                   'exclusive_seconds': 0.})
                row['calls'] += 1
                row['inclusive_seconds'] += elapsed
                row['exclusive_seconds'] += elapsed - children[0]

        self.patches.enter_context(patch.object(owner, method, timed))

    def snapshot(self, elapsed):
        return {'phases': self.rows,
                'unattributed_seconds': elapsed - sum(r['exclusive_seconds'] for r in self.rows.values())}


def call_profile(profiler):
    rows = []
    for (path, line, name), (primitive, total, own, cumulative, _) in pstats.Stats(profiler).stats.items():
        rows.append({'file': path, 'line': line, 'function': name,
                     'primitive_calls': primitive, 'calls': total,
                     'self_seconds': own, 'cumulative_seconds': cumulative})
    return {'top_cumulative': sorted(rows, key=lambda r: r['cumulative_seconds'], reverse=True)[:40],
            'top_self': sorted(rows, key=lambda r: r['self_seconds'], reverse=True)[:40]}


def process_vram_mib():
    """Driver snapshot outside timing; includes context/models/graphs, not a peak."""
    try:
        output = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
             '--format=csv,noheader,nounits'], text=True, stderr=subprocess.DEVNULL)
        return sum(float(memory) for pid, memory in
                   (line.split(',') for line in output.splitlines())
                   if int(pid) == os.getpid())
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None


def scene_record(state):
    """Fields consumed by placement initialization, solving and filtering.

    This is a posegen corpus, not a resumable MCTS checkpoint. Simulation
    trajectories and action history are deliberately not reconstructed.
    """
    return {'object_ids': list(state.object_ids),
            'placed_object_indices': list(state.placed_object_indices),
            'object_poses': {str(key): value.tolist()
                             for key, value in sorted(state.object_poses.items())}}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def encode_diagnostics(value):
    # Preserve arrays: reconstructing them as nested lists would change the
    # adapter's diagnostic-copy cost and invalidate host-time comparisons.
    if isinstance(value, np.ndarray):
        return {'type': 'array', 'dtype': value.dtype.str, 'shape': value.shape,
                'value': value.tolist()}
    if isinstance(value, np.generic):
        return {'type': 'scalar', 'dtype': value.dtype.str, 'value': value.item()}
    if isinstance(value, dict):
        return {'type': 'dict', 'value': [[encode_diagnostics(k), encode_diagnostics(v)]
                                         for k, v in value.items()]}
    if isinstance(value, (tuple, list)):
        return {'type': type(value).__name__, 'value': [encode_diagnostics(v) for v in value]}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f'unsupported diagnostic type: {type(value).__name__}')


def decode_diagnostics(value):
    if not isinstance(value, dict):
        return value
    kind, data = value['type'], value['value']
    if kind == 'array':
        return np.array(data, dtype=value['dtype']).reshape(value['shape'])
    if kind == 'scalar':
        return np.dtype(value['dtype']).type(data)
    if kind == 'dict':
        return {decode_diagnostics(k): decode_diagnostics(v) for k, v in data}
    if kind in ('list', 'tuple'):
        values = [decode_diagnostics(v) for v in data]
        return tuple(values) if kind == 'tuple' else values
    raise ValueError(f'unknown diagnostic encoding: {kind}')


def frontier_corpus(batches):
    scenes, rows = {}, []
    for batch in batches:
        jobs = []
        for request_index, state, index, proposal in batch:
            scene = scene_record(state)
            key = digest(scene)
            scenes[key] = scene
            jobs.append({'request_index': request_index, 'scene': key,
                         'object_index': index, 'pose': proposal.pose.tolist(),
                         'score': proposal.score,
                         'diagnostics': encode_diagnostics(dict(proposal.diagnostics))})
        rows.append({'scene_count': len({job['scene'] for job in jobs}), 'jobs': jobs})
    return {'schema': 2, 'scenes': scenes, 'batches': rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apps', type=Path, default=workload.ROOT.parent / 'stacking-apps')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=('replay', 'throughput', 'frontier', 'search'), default='replay')
    p.add_argument('--capture-frontier', type=Path, help='search: save actual placement submissions as JSON[.gz]')
    p.add_argument('--frontier', type=Path, help='frontier: replay mixed-scene submissions from this corpus')
    p.add_argument('--frontier-layout', choices=('submitted', 'pooled'), default='submitted',
                   help='frontier: preserve submission boundaries, or pool independent recorded jobs offline')
    p.add_argument('--backend', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=3)
    p.add_argument('--seconds', type=float, default=20)
    p.add_argument('--root-proposals', type=int,
                   help='search: override CEM population, preserving the configured elite fraction')
    p.add_argument('--reference', type=Path, help='require exact replay outputs against this GPU report')
    p.add_argument('--scene', type=Path)
    p.add_argument('--proposals', type=int, default=288)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--host-profile', choices=('phases', 'calls'),
                   help='CUDA replay only: low-overhead phase timers or separate cProfile diagnostics')
    p.add_argument('--cuda-profile', action='store_true',
                   help='bracket the first measured CUDA replay with cudaProfilerStart/Stop for Nsight')
    args = p.parse_args()
    if min(args.batch, args.steps, args.repeats, args.proposals) < 1 or args.seconds <= 0:
        p.error('batch, steps, repeats, proposals and seconds must be positive')
    if args.reference and args.mode == 'search':
        p.error('--reference requires frozen replay; timed searches may take different branches')
    if args.host_profile and (args.backend != 'cuda' or args.mode == 'search'):
        p.error('--host-profile requires CUDA replay or throughput mode (serialized host work)')
    if args.cuda_profile and (args.backend != 'cuda' or args.mode == 'search'):
        p.error('--cuda-profile requires CUDA replay or throughput mode')
    if args.output.exists():
        p.error('output exists; keep previous evidence')
    if args.capture_frontier and (args.mode != 'search' or args.capture_frontier.exists()):
        p.error('--capture-frontier requires search mode and a new output path')
    if (args.mode == 'frontier') != bool(args.frontier):
        p.error('--mode frontier requires --frontier, and vice versa')
    if args.frontier and args.scene:
        p.error('frontier inputs already contain their own scenes')
    if args.frontier_layout != 'submitted' and not args.frontier:
        p.error('--frontier-layout requires --frontier')
    if args.root_proposals is not None and (args.mode != 'search' or args.root_proposals < 1):
        p.error('--root-proposals requires search mode and a positive population')
    cuda_profiler = ctypes.CDLL('libcudart.so') if args.cuda_profile else None
    def set_cuda_profile(start):
        status = (cuda_profiler.cudaProfilerStart() if start
                  else cuda_profiler.cudaProfilerStop())
        if status:
            raise RuntimeError(f'CUDA profiler API failed: {status}')
    for path in ('packages/stacking-common/src', 'apps/excavator/src'):
        sys.path.insert(0, str(args.apps / path))
    from stacking_common.domain import State
    from stacking_excavator import ExcavatorApplication
    from stacking_common.actions.core_solver import CorePlacementPoseSolver
    from stacking_common.actions.cuda_solver import CudaPlacementPoseSolver
    from stacking_common.actions.types import PlanarPlacement
    from stacking_common.search import EvaluationFidelity, MCTSNode, MCTSSession
    from stacking_common.workflows.mcts_reporting import search_statistics

    CudaPlacementPoseSolver.batch_size = args.batch  # benchmark only; no profile mutation
    base = ExcavatorApplication.from_repository(args.apps)
    ids = list(base.inventory_profile.object_ids)
    inventory = base.load_inventory(ids, {i: [0., 0., 0., 0., 0., 0., 1.] for i in ids})

    def build(backend):
        cem = replace(base.mcts_profile.root_cem, seed=args.seed)
        if args.root_proposals is not None:
            cem = replace(cem, population=args.root_proposals,
                          elite=max(1, round(cem.elite * args.root_proposals / cem.population)))
        app = replace(base, posegen_profile=replace(base.posegen_profile, backend=backend),
                      mcts_profile=replace(base.mcts_profile, root_cem=cem))
        env = app.build_environment(inventory, app.build_core_backend(inventory, EvaluationFidelity.SHORT))
        reset = env.reset()
        root = MCTSNode(state=reset.state, observation=reset.observation)
        if args.scene:
            placed = json.loads(args.scene.read_text())['placed']
            state = State(ids, [ids.index(x['object_id']) for x in placed],
                          {x['object_id']: np.array(x['pose']) for x in placed}, [], [])
            env.restore(state)
            root = MCTSNode(state=env.snapshot(), observation=env.observation())
        search = app.build_mcts(inventory, rng=random.Random(args.seed))
        return app, env, search, root

    def request(app, iterations):
        return replace(app.default_mcts_request(), iterations=iterations,
                       max_time_seconds=args.seconds,
                       final_validation_reserve_seconds=min(5., args.seconds / 4))

    report = {'mode': args.mode, 'backend': args.backend, 'batch': args.batch,
              'seed': args.seed, 'seconds_per_search': args.seconds,
              'core': workload.fingerprint(workload.ROOT), 'binary': workload.native_identity(),
              'apps': workload.fingerprint(args.apps), 'object_count': len(ids),
              'harness_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scene': str(args.scene) if args.scene else 'empty',
              'scene_sha256': hashlib.sha256(args.scene.read_bytes()).hexdigest() if args.scene else None,
              'host_profile': args.host_profile,
              'cuda_profile': args.cuda_profile,
              'notes': 'Unmodified app geometry/tolerances. CUDA timed runs assert zero CPU pose solves; simulation remains CPU.'}
    sources = list((args.apps / 'packages/stacking-common/src/stacking_common/actions').glob('*.py'))
    sources += list((args.apps / 'packages/stacking-common/src/stacking_common/search').rglob('*.py'))
    sources += list((args.apps / 'apps/excavator/config').rglob('*.yml'))
    report['apps_sources_sha256'] = {
        str(path.relative_to(args.apps)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(sources)}
    jobs = []
    if args.mode == 'frontier':
        corpus = workload.read_json(args.frontier)
        if corpus['schema'] != 2:
            raise ValueError('unsupported frontier corpus schema')
        states = {key: State(value['object_ids'], value['placed_object_indices'],
                            {int(k): np.array(v) for k, v in value['object_poses'].items()}, [], [])
                  for key, value in corpus['scenes'].items()}
        if any(digest(scene_record(state)) != key for key, state in states.items()):
            raise ValueError('frontier scene content does not match its identity')
        if any(state.object_ids != ids for state in states.values()):
            raise ValueError('frontier inventory differs from the current application')
        batches = [batch for batch in corpus['batches']
                   if len({job['scene'] for job in batch['jobs']}) > 1]
        if not batches:
            raise ValueError('capture contains no mixed-scene submissions')
        frozen = [job for batch in batches for job in batch['jobs']]
        jobs = [(job['request_index'], states[job['scene']], job['object_index'],
                 PlanarPlacement(np.array(job['pose']), job['score'], decode_diagnostics(job['diagnostics'])))
                for job in frozen]
        report['proposal_count'] = len(jobs)
        report['proposal_sha256'] = digest({'scenes': corpus['scenes'], 'jobs': frozen})
        report['frontier'] = {'source': str(args.frontier),
                              'sha256': hashlib.sha256(args.frontier.read_bytes()).hexdigest(),
                              'mixed_batches': len(batches),
                              'layout': args.frontier_layout,
                              'scene_count': len({job['scene'] for job in frozen}),
                              'placed_counts': dict(Counter(len(j[1].placed_object_indices) for j in jobs)),
                              'batch_sizes': [len(batch['jobs']) for batch in batches]}
        print('captured mixed-frontier proposals', len(jobs), flush=True)
    elif args.mode != 'search':
        app, env, search, root = build('cpu')
        original = search.action_generator._build_jobs
        def collect(batch):
            batch = tuple(batch)
            jobs.extend(batch)
            return original(batch)
        search.action_generator._build_jobs = collect
        try:
            if args.scene or args.mode == 'throughput':
                gen = search.action_generator
                available = sum(
                    index not in root.state.placed_object_indices
                    and object_id not in gen.config.banned_object_ids
                    for index, object_id in enumerate(root.state.object_ids))
                if args.mode == 'throughput' and available:
                    gen.config = replace(gen.config, max_poses_per_object=max(
                        gen.config.max_poses_per_object,
                        (args.proposals + available - 1) // available))
                report['sampling_max_poses_per_object'] = gen.config.max_poses_per_object
                proposals = search.action_generator._proposal_stream(
                    root.state, root.observation, app.default_mcts_request().root_sampling_priority)
                jobs.extend((0, root.state, index, proposal)
                            for index, proposal in proposals[:args.proposals])
                if args.mode == 'throughput' and len(jobs) != args.proposals:
                    raise ValueError(f'requested {args.proposals} proposals, only {len(jobs)} available')
            else:
                search.search(root, request(app, 2))
        finally:
            search.close()
            env.close()
        report['proposal_count'] = len(jobs)
        report['unique_proposal_count'] = len({
            (j[2], tuple(j[3].pose.tolist()), tuple(j[1].placed_object_indices))
            for j in jobs})
        if args.mode == 'throughput' and report['unique_proposal_count'] != len(jobs):
            raise ValueError('throughput pool contains duplicate proposals')
        report['proposal_sha256'] = hashlib.sha256(json.dumps([
            [j[2], j[3].pose.tolist(), list(j[1].placed_object_indices)] for j in jobs]).encode()).hexdigest()
        print('captured proposals', len(jobs), flush=True)

    app, env, search, root = build(args.backend)
    gen = search.action_generator
    report['search_config'] = workload.plain(asdict(search.config))
    report['root_cem_config'] = workload.plain(asdict(app.mcts_profile.root_cem))
    report['cpu_pose_workers'] = len(gen.pose_solvers) if args.backend == 'cpu' else 0
    captured_batches = []
    search_batches = []
    if args.mode == 'search':
        build_jobs = gen._build_jobs
        def capture_jobs(batch):
            batch = tuple(batch)
            search_batches.append({'size': len(batch),
                                   'state_requests': len({id(job[1]) for job in batch}),
                                   'placed_counts': sorted({len(job[1].placed_object_indices) for job in batch})})
            if args.capture_frontier:
                captured_batches.append(batch)
            return build_jobs(batch)
        gen._build_jobs = capture_jobs
    gpu = gen.pose_solver
    report['workspace_bytes'] = gpu.cuda_generator.allocated_bytes if args.backend == 'cuda' else 0
    report['process_vram_after_setup_mib'] = process_vram_mib() if args.backend == 'cuda' else None
    metrics = {}
    metrics_lock = threading.Lock()
    solve = CorePlacementPoseSolver.solve
    def timed_cpu(self, *values):
        if args.backend == 'cuda':
            raise AssertionError('GPU-only pose generation invoked a CPU pose solve')
        start = time.perf_counter()
        result = solve(self, *values)
        elapsed = time.perf_counter() - start
        with metrics_lock:
            metrics['cpu_calls'] += 1
            metrics['cpu_summed_seconds'] += elapsed
        return result
    if args.backend == 'cuda':
        native = gpu.cuda_generator
        def timed_gpu(items):
            start = time.perf_counter()
            result = native.solve(items)
            metrics['gpu_calls'] += 1
            seconds = time.perf_counter() - start
            metrics['gpu_seconds'] += seconds
            metrics['gpu_batches'].append({'size': len(items), 'seconds': seconds})
            metrics['gpu_stage_statuses'].update(r.status.name for r in result)
            return result
        gpu.cuda_generator = SimpleNamespace(solve=timed_gpu)
    finish = gen._finish_candidate
    records = []
    scene_keys = {}
    def record(state, index, proposal, initial, solved, **kwargs):
        result = finish(state, index, proposal, initial, solved, **kwargs)
        row = {'object_id': inventory[index].object_id, 'proposal': proposal.pose.tolist(),
               'placed': list(state.placed_object_indices), 'pose': solved.pose.tolist(),
               'c_gap': solved.c_gap, 'c_feq': solved.c_feq, 'converged': solved.converged,
               'valid': solved.valid, 'accepted': result[0] is not None, 'rejection': result[1],
               'gpu_failure': solved.diagnostics.get('posegen_cuda_failure_reason'),
               'retry': solved.diagnostics.get('posegen_cpu_retry', False),
               'retry_reason': solved.diagnostics.get('posegen_cpu_retry_reason'),
               'stages': solved.diagnostics.get('posegen_cuda_stage_statuses', ())}
        if args.mode == 'frontier':
            # Keep state references to prevent ID reuse, and distinguish equal
            # placed IDs with different poses. Populate outside timed work.
            row['scene'] = scene_keys[id(state)]
        records.append(row)
        return result
    gen._finish_candidate = record
    if args.mode == 'frontier':
        scene_keys = {id(job[1]): digest(scene_record(job[1])) for job in jobs}
    host_timers = HostTimers()
    if args.host_profile == 'phases':
        host_timers.wrap(gen, '_initialize_candidate', 'initialization')
        host_timers.wrap(gpu, 'solve_batch', 'continuation')
        host_timers.wrap(gpu, '_prepare_problem_scene', 'scene_preparation')
        host_timers.wrap(gpu, '_problem', 'problem_construction')
        host_timers.wrap(gpu.scene_builder, 'build', 'scene_construction')
        host_timers.wrap(gpu, '_scheduled_config', 'scheduled_config')
        host_timers.wrap(gpu, '_placement_result', 'result_conversion')
        host_timers.wrap(gpu, '_diagnostics', 'result_diagnostics')
        host_timers.wrap(gpu.cuda_generator, 'solve', 'native_solve')
        host_timers.wrap(gen, '_finish_candidate', 'candidate_output')
        for index, placement_filter in enumerate(gen.filters):
            host_timers.wrap(placement_filter, 'evaluate',
                             f'filter_{index}_{type(placement_filter).__name__}')
    report['runs'] = []
    session = MCTSSession(search, root) if args.mode == 'search' else None
    try:
        for i in range(args.steps if session else args.repeats + 1):
            metrics = {'cpu_calls': 0, 'cpu_summed_seconds': 0., 'gpu_calls': 0,
                       'gpu_seconds': 0., 'gpu_stage_statuses': Counter(), 'gpu_batches': []}
            records = []
            search_batches = []
            host_timers.reset()
            profiler = cProfile.Profile() if args.host_profile == 'calls' and i > 0 else None
            with patch.object(CorePlacementPoseSolver, 'solve', timed_cpu):
                if profiler:
                    profiler.enable()
                capture = args.cuda_profile and i == 1
                if capture:
                    set_cuda_profile(True)
                try:
                    start = time.perf_counter()
                    if session:
                        result = session.search(request(app, 100000))
                    elif args.mode == 'frontier' and args.frontier_layout == 'submitted':
                        offset = 0
                        for size in report['frontier']['batch_sizes']:
                            gen._build_jobs(jobs[offset:offset + size])
                            offset += size
                    else:
                        result = gen._build_jobs(jobs)
                    elapsed = time.perf_counter() - start
                finally:
                    if capture:
                        set_cuda_profile(False)
                if profiler:
                    profiler.disable()
            row = {'step' if session else 'repeat': i, 'seconds': elapsed, **metrics,
                   'pose_candidates': len(records), 'pose_accepted': sum(r['accepted'] for r in records),
                   'invalid_results': sum(not r['valid'] for r in records),
                   'gpu_failures': dict(Counter(r['gpu_failure'] for r in records if not r['valid'])),
                   'cpu_retries': sum(r['retry'] for r in records),
                   'retry_reasons': dict(Counter(r['retry_reason'] for r in records if r['retry'])),
                   'records': sorted(records, key=lambda r: (r.get('scene', ''), r['placed'], r['object_id'], r['proposal']))}
            row['usable_results'] = len(records) - row['invalid_results']
            row['proposals_per_second'] = len(records) / elapsed
            row['usable_per_second'] = row['usable_results'] / elapsed
            row['accepted_per_second'] = row['pose_accepted'] / elapsed
            row['process_vram_mib'] = process_vram_mib() if args.backend == 'cuda' else None
            if args.host_profile == 'phases':
                row['host_timing'] = host_timers.snapshot(elapsed)
            if profiler:
                row['call_profile'] = call_profile(profiler)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                profile_path = args.output.with_suffix(f'.repeat-{i}.prof')
                profiler.dump_stats(str(profile_path))
                row['profile_path'] = str(profile_path)
            if session:
                row['placement_batches'] = search_batches
                row['budget_overshoot_seconds'] = max(0., elapsed - args.seconds)
                row['search'] = search_statistics(result, elapsed, search, step=i+1)
                selected = result.selected
                row['selected'] = None if selected is None else {
                    'object_id': selected.action.object_id, 'pose': selected.action.pose.tolist(),
                    'failed': selected.state.failed, 'selectable': selected.selectable,
                    'reward': selected.reward, 'placed_count': len(selected.state.placed_object_indices),
                    'target_IoU': selected.info.get('target_IoU')}
                if selected is not None:
                    session.promote(selected)
            report['runs'].append(row)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, default=workload.plain)+'\n')
            print(json.dumps({k:v for k,v in row.items() if k not in
                              ('records','search','gpu_batches','host_timing','call_profile')}), flush=True)
            if session and result.selected is None:
                break
        if not session:
            report['median_seconds'] = statistics.median(r['seconds'] for r in report['runs'][1:])
            for metric in ('proposals_per_second', 'usable_per_second', 'accepted_per_second'):
                report['median_' + metric] = statistics.median(r[metric] for r in report['runs'][1:])
            expected = json.dumps(report['runs'][1]['records'], sort_keys=True)
            report['deterministic_records'] = all(
                json.dumps(run['records'], sort_keys=True) == expected for run in report['runs'])
        if args.reference:
            reference = json.loads(args.reference.read_text())
            same_inputs = reference['proposal_sha256'] == report['proposal_sha256']
            # JSON stores the adapter's status tuples as lists. Compare the
            # serialized fields rather than their Python container types.
            expected = json.dumps(reference['runs'][1]['records'], sort_keys=True)
            same_outputs = all(json.dumps(run['records'], sort_keys=True) == expected
                               for run in report['runs'])
            report['exact_reference_match'] = same_inputs and same_outputs
        args.output.write_text(json.dumps(report, indent=2, default=workload.plain)+'\n')
        if args.reference and not report['exact_reference_match']:
            raise SystemExit('Replay inputs or outputs changed; see saved report')
        if args.capture_frontier:
            corpus = frontier_corpus(captured_batches)
            corpus['source_report'] = str(args.output)
            corpus['source'] = {key: report[key] for key in
                                ('backend', 'batch', 'seed', 'scene', 'scene_sha256',
                                 'core', 'binary', 'apps', 'apps_sources_sha256',
                                 'harness_sha256', 'search_config', 'root_cem_config')}
            workload.write_json(args.capture_frontier, corpus)
        if not session and not report['deterministic_records']:
            raise SystemExit('Nondeterministic candidate outputs; see saved report')
    finally:
        host_timers.patches.close()
        search.close()
        env.close()


if __name__ == '__main__':
    main()
