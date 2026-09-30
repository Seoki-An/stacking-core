"""Capture consumer posegen inputs, then replay frozen CPU worker streams.

Capture requires stacking-apps. Replay needs only NumPy and stacking_core.
All four continuation stages, including their actual input poses/configurations,
are frozen. Replay measures identical native work, not a new MCTS search.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import enum
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import stacking_core as core

ROOT = Path(__file__).resolve().parents[1]


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, enum.Enum):
        return value.name
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return {name: plain(getattr(value, name)) for name in dir(type(value))
            if not name.startswith('_') and isinstance(getattr(type(value), name), property)}


def fingerprint(directory):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(directory), *args])
    return {'revision': git('rev-parse', 'HEAD').decode().strip(),
            'tracked_diff_sha256': hashlib.sha256(git('diff', 'HEAD')).hexdigest()}


def native_identity():
    binary = Path(core._native.__file__)
    return {'path': str(binary), 'sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
            'harness_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()
    if path.name.endswith('.gz'):
        data = gzip.compress(data, mtime=0)
    with path.open('xb') as stream:
        stream.write(data)


def read_json(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.name.endswith('.gz') else data)


def result_record(result):
    return {'optimal_pose': plain(result.optimal_pose), 'c_feq': result.c_feq,
            'c_comp': result.c_comp, 'c_gap': result.c_gap,
            'net_wrench': plain(result.net_wrench),
            'contact_force': plain(result.contact_force),
            'contact_point': plain(result.contact_point),
            'contact_normal': plain(result.contact_normal),
            'solver': plain(result.solver)}


class RecordingSceneBuilder:
    """Retain constructor inputs before pose_t normalizes each quaternion."""
    def __init__(self, builder):
        self.builder = builder
        self.pose_inputs = {}

    def __getattr__(self, name):
        return getattr(self.builder, name)

    def build(self, objects, fixed_bodies=()):
        self.pose_inputs = {
            self.builder.entity_id(obj.object_index): plain(obj.pose) for obj in objects}
        self.pose_inputs.update({body.id: plain(body.pose) for body in fixed_bodies})
        # CorePlacementPoseSolver's fixed target is identity-oriented. Other
        # fixed-body inputs need their original constructor pose to be captured.
        for body in fixed_bodies:
            if list(body.pose[3:]) != [0., 0., 0., 1.]:
                raise ValueError('capture requires original poses for rotated fixed bodies')
        return self.builder.build(objects, fixed_bodies)


class RecordingGenerator:
    def __init__(self, generator, worker, owner, scene_builder):
        self.generator, self.worker, self.owner = generator, worker, owner
        self.scene_builder = scene_builder

    @property
    def config(self):
        return self.generator.config

    @config.setter
    def config(self, value):
        self.generator.config = value

    def solve(self, problem):
        row = {'worker': self.worker, 'batch': self.owner['batch'],
               'config': plain(self.config), 'frame_id': problem.scene.frame_id,
               'bodies': [plain(body) for body in problem.scene.bodies],
               'candidate': problem.candidate, 'targets': problem.targets,
               'boundaries': problem.boundaries}
        for body in row['bodies']:
            body['pose'] = self.scene_builder.pose_inputs[body['id']]
        result, profile = self.generator.solve_profiled(problem)
        row['reference'] = result_record(result)
        row['profile'] = plain(profile)
        self.owner['streams'][self.worker].append(row)
        return result


def capture(args):
    apps = args.apps.resolve()
    for rel in ('packages/stacking-common/src', f'apps/{args.platform}/src'):
        sys.path.insert(0, str(apps / rel))
    from stacking_common.assets import _parse_object_asset
    from stacking_common.domain import State
    from stacking_common.search import ActionGenerationRequest
    if args.platform == 'excavator':
        from stacking_excavator import ExcavatorApplication as Application
    else:
        from stacking_tabletop import TabletopApplication as Application
    app = Application.from_repository(apps)
    app = replace(app, mcts_profile=replace(app.mcts_profile,
                  root_cem=replace(app.mcts_profile.root_cem, seed=args.seed)))
    ids = list(app.inventory_profile.object_ids)
    inventory = app.load_inventory(ids, {i: [0., 0., 0., 0., 0., 0., 1.] for i in ids})
    state_spec = read_json(args.scene) if args.scene else {'placed': []}
    placed = state_spec['placed']
    state = State(ids, [ids.index(row['object_id']) for row in placed],
                  {row['object_id']: np.asarray(row['pose'], dtype=float) for row in placed},
                  [], [])
    # Observation construction only; no hardware or simulation transition.
    observation_builder, _ = app._build_state_evaluators(inventory)
    observation = observation_builder.build(state)
    workers = app.mcts_profile.parallel.effective_workers
    solvers = [app.build_pose_solver(inventory) for _ in range(workers)]
    generator = app.build_action_generator(inventory, solvers[0], worker_pose_solvers=solvers[1:])
    owner = {'batch': 0, 'streams': [[] for _ in solvers]}
    for worker, solver in enumerate(solvers):
        solver.scene_builder = RecordingSceneBuilder(solver.scene_builder)
        solver.generator = RecordingGenerator(
            solver.generator, worker, owner, solver.scene_builder)
    models = []
    sources = {}
    for obj in inventory:
        source = apps / app.inventory_profile.model_directory / f'model_{obj.object_id}.obj'
        asset = _parse_object_asset(source)
        sources[str(source.relative_to(apps))] = hashlib.sha256(source.read_bytes()).hexdigest()
        models.append({'id': obj.body_model.id, 'nodes': [plain(g.points) for g in obj.geometries],
                       'mass': obj.mass, 'inertia': plain(obj.inertia),
                       'frictions': [c.friction for c in asset.components],
                       'sharpnesses': [int(round(g.sharpness)) for g in obj.geometries],
                       'epsilon': np.finfo(float).eps})
    profile = app.posegen_profile
    models.append({'id': profile.target_model_id, 'nodes': [plain(inventory.target.points)],
                   'mass': 1., 'inertia': np.eye(3).tolist(),
                   'frictions': [profile.target_friction],
                   'sharpnesses': [profile.target_sharpness], 'epsilon': profile.target_epsilon})
    if len({m['id'] for m in models}) != len(models):
        raise ValueError('model ID collision in capture registry')
    batches = []
    try:
        for batch in range(args.batches):
            owner['batch'] = batch
            begin = time.perf_counter()
            result = generator.generate(state, observation, ActionGenerationRequest(
                max_candidates=args.batch_size, attempt_offset=batch * args.batch_size))
            batches.append({'batch': batch, 'attempts': result.attempts,
                            'accepted': len(result.candidates),
                            'rejections': dict(result.rejection_counts),
                            'capture_seconds': time.perf_counter() - begin})
    finally:
        generator.close()
    rows = [row for stream in owner['streams'] for row in stream]
    if not rows:
        raise RuntimeError('capture produced no native pose solves')
    write_json(args.output, {'schema': 1, 'platform': args.platform, 'seed': args.seed,
        'scene': state_spec, 'native': native_identity(), 'source': {'core': fingerprint(ROOT), 'apps': fingerprint(apps),
                                     'assets': sources},
        'worker_count': workers, 'batch_size': args.batch_size,
        'models': models, 'batches': batches, 'streams': owner['streams']})
    print(json.dumps({'output': str(args.output), 'solves': len(rows), 'batches': batches}))


def restore_config(value):
    config = core.PosegenConfig()
    for section, values in value.items():
        part = getattr(config, section)
        for name, item in values.items():
            if name == 'method':
                item = getattr(core.PosegenForceSolver, item)
            elif name == 'k_wrench':
                item = np.asarray(item, dtype=float)
            setattr(part, name, item)
        setattr(config, section, part)
    return config


def prepare(workload):
    if workload['schema'] != 1:
        raise ValueError('unsupported workload schema')
    models = {m['id']: core.BodyModel.dsf_components(
        m['id'], [np.asarray(nodes, dtype=float) for nodes in m['nodes']],
        m['mass'], np.asarray(m['inertia'], dtype=float), m['frictions'],
        m['sharpnesses'], m['epsilon']) for m in workload['models']}
    streams = []
    for stream in workload['streams']:
        prepared = []
        for row in stream:
            bodies = [core.BodyInstance(
                b['id'], models[b['model_id']], np.asarray(b['pose'], dtype=float),
                np.asarray(b['linear'], dtype=float), np.asarray(b['angular'], dtype=float),
                getattr(core.Mobility, b['mobility'])) for b in row['bodies']]
            scene = core.SceneSnapshot(row['frame_id'], bodies)
            problem = core.PosegenProblem(scene, row['candidate'], row['targets'], row['boundaries'])
            prepared.append((row, restore_config(row['config']), problem))
        streams.append(prepared)
    return streams


def compare(actual, expected, path=''):
    """Check every returned numerical field and all discrete solver diagnostics."""
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise AssertionError(f'result keys differ at {path}')
        for key in expected:
            compare(actual[key], expected[key], f'{path}/{key}')
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise AssertionError(f'result lengths differ at {path}')
        for index, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f'{path}/{index}')
    elif isinstance(expected, (bool, str, int)):
        if actual != expected:
            raise AssertionError(f'result differs at {path}: {actual} != {expected}')
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10, err_msg=path)


def run(streams, batch_count, workers, profiled=False):
    generators = [core.PoseGenerator() for _ in streams]
    rows = [[] for _ in streams]
    # Worker ownership/order is unchanged even in serial mode, preserving caches.
    def work(worker, batch):
        for spec, config, problem in streams[worker]:
            if spec['batch'] != batch:
                continue
            generator = generators[worker]
            generator.config = config
            begin = time.perf_counter()
            if profiled:
                result, profile = generator.solve_profiled(problem)
            else:
                result, profile = generator.solve(problem), None
            seconds = time.perf_counter() - begin
            rows[worker].append((spec, result, profile, seconds))
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    begin = time.perf_counter()
    try:
        batch_seconds = []
        for batch in range(batch_count):
            start = time.perf_counter()
            if pool:
                futures = [pool.submit(work, w, batch) for w in range(len(streams))
                           if any(row[0]['batch'] == batch for row in streams[w])]
                for future in futures:
                    future.result()
            else:
                for worker in range(len(streams)):
                    work(worker, batch)
            batch_seconds.append(time.perf_counter() - start)
        elapsed = time.perf_counter() - begin
    finally:
        if pool:
            pool.shutdown()
    results = [row for stream in rows for row in stream]
    # Validation and conversion run outside the measured interval.
    for spec, result, _, _ in results:
        compare(result_record(result), spec['reference'])
    if profiled:
        for spec, result, profile, _ in results:
            validate_profile(profile, result)
            compare(strip_timings(plain(profile)), strip_timings(spec['profile']), 'profile')
    return elapsed, batch_seconds, results


def strip_timings(value):
    if isinstance(value, dict):
        return {k: strip_timings(v) for k, v in value.items() if not k.endswith('_seconds')}
    if isinstance(value, list):
        return [strip_timings(v) for v in value]
    return value


def validate_profile(profile, result):
    assert len(profile.evaluations) == result.solver.objective_evals
    assert sum(e.accepted for e in profile.evaluations) == result.solver.accepted_iters + 1
    for e in profile.evaluations:
        assert e.incidences == e.ground_contacts + 2 * e.pair_contacts
        assert sum(e.body_degrees) == e.incidences
        assert len(e.body_degrees) == e.force_nodes
        assert max(e.body_degrees, default=0) == e.max_body_degree
        assert e.evaluation_seconds >= e.collision_seconds + e.graph_seconds + e.force_seconds


def distribution(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {'count': 0}
    return {'count': len(a), 'min': float(a.min()), 'p50': float(np.percentile(a, 50)),
            'p95': float(np.percentile(a, 95)), 'p99': float(np.percentile(a, 99)),
            'max': float(a.max()), 'sum': float(a.sum())}


def summarize_profiles(rows):
    profiles = [plain(p) for _, _, p, _ in rows]
    evaluations = [e for p in profiles for e in p['evaluations']]
    solve_fields = ('bodies', 'scene_body_pairs', 'scene_geometry_pairs',
                    'scene_ground_contacts', 'scene_pair_contacts', 'setup_seconds', 'solve_seconds')
    eval_fields = ('body_pairs', 'geometry_pairs', 'candidate_queries', 'force_nodes',
                   'ground_contacts', 'pair_contacts', 'incidences', 'max_body_degree',
                   'collision_seconds', 'graph_seconds', 'force_seconds', 'evaluation_seconds')
    values = {name: [p[name] for p in profiles] for name in solve_fields}
    for name in ('geometries_per_body', 'nodes_per_dsf'):
        values[name] = [v for p in profiles for v in p[name]]
    values['geometry_instances'] = [sum(p['geometries_per_body']) for p in profiles]
    values['dsf_nodes_per_scene'] = [sum(p['nodes_per_dsf']) for p in profiles]
    for name in eval_fields:
        values[name] = [e[name] for e in evaluations]
    values['contacts'] = [e['ground_contacts'] + e['pair_contacts'] for e in evaluations]
    values['body_degrees'] = [d for e in evaluations for d in e['body_degrees']]
    values['other_objective_seconds'] = [e['evaluation_seconds'] - e['collision_seconds']
        - e['graph_seconds'] - e['force_seconds'] for e in evaluations]
    values['force_iters'] = [e['force_solver']['iters'] for e in evaluations]
    values['outer_iters'] = [r.solver.iters for _, r, _, _ in rows]
    values['objective_evals'] = [r.solver.objective_evals for _, r, _, _ in rows]
    return {'distributions': {k: distribution(v) for k, v in values.items()},
            'scene_reuses': sum(p['scene_reused'] for p in profiles),
            'rejected_evaluations': sum(not e['accepted'] for e in evaluations),
            'force_nonconverged_evaluations': sum(not e['force_solver']['converged'] for e in evaluations),
            'outer_nonconverged_solves': sum(not r.solver.converged for _, r, _, _ in rows)}


def replay(args):
    workload = read_json(args.input)
    started = time.perf_counter()
    streams = prepare(workload)
    setup_seconds = time.perf_counter() - started
    workers = args.workers or workload['worker_count']
    count = sum(map(len, streams))
    modes = []
    for threads in dict.fromkeys((1, workers)):
        # Warm code/pages, then reset all generators for each measured replay.
        run(streams, len(workload['batches']), threads)
        runs = []
        for _ in range(args.repeats):
            elapsed, batches, rows = run(streams, len(workload['batches']), threads)
            runs.append({'wall_seconds': elapsed, 'solves_per_second': count / elapsed,
                         'batch_seconds': batches,
                         'call_seconds': distribution([row[3] for row in rows])})
        modes.append({'workers': threads, 'runs': runs,
                      'wall_seconds': distribution([r['wall_seconds'] for r in runs])})
    _, _, rows = run(streams, len(workload['batches']), 1, profiled=True)
    report = {'schema': 1, 'workload': args.input.name,
        'workload_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
        'source': fingerprint(ROOT), 'platform': platform.platform(),
        'processor': next((line.split(':', 1)[1].strip() for line in
                           Path('/proc/cpuinfo').read_text().splitlines()
                           if line.startswith('model name')), platform.processor()),
        'cpu_count': os.cpu_count(),
        'affinity_count': len(os.sched_getaffinity(0)),
        'python': sys.version, 'native': native_identity(),
        'thread_environment': {k: os.environ.get(k) for k in
                               ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
        'setup_seconds_excluded': setup_seconds, 'solves': count,
        'timing_scope': 'Prepared frozen native stage inputs; config assignment, Python dispatch and worker scheduling included; model/scene construction and result validation excluded. Independent worker cache histories preserved in both modes.',
        'baseline': modes, 'profile': summarize_profiles(rows),
        'profiles': [{'worker': s['worker'], 'batch': s['batch'], 'profile': plain(p)}
                     for s, _, p, _ in rows]}
    write_json(args.output, report)
    print(json.dumps({k: report[k] for k in ('workload', 'solves', 'baseline', 'profile')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    cap = commands.add_parser('capture')
    cap.add_argument('--apps', type=Path, default=ROOT.parent / 'stacking-apps')
    cap.add_argument('--platform', choices=('tabletop', 'excavator'), required=True)
    cap.add_argument('--scene', type=Path, help='JSON with a placed list of object_id and pose records')
    cap.add_argument('--batch-size', type=int, default=32)
    cap.add_argument('--batches', type=int, default=2)
    cap.add_argument('--seed', type=int, default=0)
    cap.add_argument('--output', type=Path, required=True)
    cap.set_defaults(function=capture)
    rep = commands.add_parser('replay')
    rep.add_argument('--input', type=Path, required=True)
    rep.add_argument('--workers', type=int, help='Default: captured consumer worker count')
    rep.add_argument('--repeats', type=int, default=3)
    rep.add_argument('--output', type=Path, required=True)
    rep.set_defaults(function=replay)
    args = parser.parse_args()
    for name in ('batch_size', 'batches', 'workers', 'repeats'):
        value = getattr(args, name, None)
        if value is not None and value <= 0:
            parser.error(f'{name} must be positive')
    if args.output.exists():
        parser.error('output already exists; choose a new path')
    args.function(args)


if __name__ == '__main__':
    main()
