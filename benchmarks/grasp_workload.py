"""Capture native grasp-sampling inputs from stacking-apps placement plans, then
replay frozen seed refinement.

Capture requires stacking-apps. Replay needs only NumPy and stacking_core. Each
sampling pass (the nominal retreat and every fallback retreat distance) freezes
its post-shuffle seeds, so replay refines identical seeds. Replay disables the
max_candidates early stop so that every seed is refined.
"""
from __future__ import annotations

import argparse
import enum
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np
import stacking_core as core

from posegen_workload import (distribution, fingerprint, native_identity, plain,
                              read_json, write_json)

ROOT = Path(__file__).resolve().parents[1]
IDENTITY = [0., 0., 0., 0., 0., 0., 1.]


def finite_json(value):
    """Spell non-finite floats as strings so strict JSON can hold them."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite_json(v) for v in value]
    return value


def restore(target, values):
    """Assign plain() values back onto a default-constructed binding object."""
    for name, value in values.items():
        current = getattr(target, name)
        if isinstance(value, dict):
            restore(current, value)
            value = current
        elif isinstance(current, enum.Enum):
            value = type(current)[value]
        elif isinstance(current, np.ndarray):
            value = np.asarray(value, dtype=current.dtype)
        setattr(target, name, value)
    return target


def model_record(model):
    return {'id': model.id, 'mass': model.mass, 'inertia': plain(model.inertia),
            'geometries': [plain(g) for g in model.geometries]}


def phase_record(phase):
    snapshot = phase.scene.snapshot
    return {'frame_id': snapshot.frame_id, 'entity_ids': list(phase.scene.entity_ids),
            'target_id': phase.target_id,
            'bodies': [{'id': b.id, 'model_id': b.model_id, 'pose': plain(b.pose),
                        'linear': plain(b.linear), 'angular': plain(b.angular),
                        'mobility': b.mobility.name} for b in snapshot.bodies]}


def seed_record(seed):
    return {'grasp': {'frame_from_grasp': plain(seed.grasp.frame_from_grasp),
                      'opening': seed.grasp.opening},
            'contact_positive': plain(seed.contact_positive),
            'contact_negative': plain(seed.contact_negative)}


def urdf_files(urdf, root):
    """The URDF and its DSF collision files, keyed by path relative to root.

    Relative resources resolve upward from the URDF directory, as in core.
    """
    files = {str(urdf.relative_to(root)): urdf.read_text()}
    for element in ET.parse(urdf).iter('dsf_vert'):
        name = Path(element.attrib['filename'])
        directory = urdf.parent
        while not (directory / name).is_file():
            if directory == root:
                raise FileNotFoundError(f'unresolved gripper DSF resource {name}')
            directory = directory.parent
        path = (directory / name).resolve()
        files[str(path.relative_to(root))] = path.read_text()
    return files


def gripper_record(gripper, urdf, root):
    return {'urdf': str(urdf.relative_to(root)), 'files': urdf_files(urdf, root),
            'frame_id': gripper.state.frame_id, 'positions': plain(gripper.state.positions),
            'root_link': gripper.root_link, 'grasp_from_root': plain(gripper.grasp_from_root),
            'opening_offset': plain(gripper.opening_offset),
            'opening_direction': plain(gripper.opening_direction),
            'opening_lower': gripper.opening_lower, 'opening_upper': gripper.opening_upper,
            'collision_bodies': [{'link': b.link, 'entity': b.entity,
                                  'model': model_record(b.body_model)}
                                 for b in gripper.collision_bodies],
            'contact_geometries': [{'entity': c.entity, 'geometry': c.geometry,
                                    'side': c.side.name, 'type': c.type.name,
                                    'order': c.order, 'enforce_contact': c.enforce_contact,
                                    'contributes_force': c.contributes_force}
                                   for c in gripper.contact_geometries]}


def capture(args):
    apps = args.apps.resolve()
    for rel in ('packages/stacking-common/src', f'apps/{args.platform}/src'):
        sys.path.insert(0, str(apps / rel))
    from stacking_common.artifacts.run_document import StackRunStore
    from stacking_common.profiles.native import load_native_solver_profile
    if args.platform == 'excavator':
        from stacking_excavator import ExcavatorApplication as Application
        from stacking_excavator.planning.native import ExcavatorNativePlanningBackend

        def build_backend(app, inventory, solver):
            return ExcavatorNativePlanningBackend(app, inventory, solver, core_module=core)
    else:
        from stacking_tabletop import TabletopApplication as Application
        from stacking_tabletop.planning.native import TabletopNativePlanningBackend

        def build_backend(app, inventory, solver):
            return TabletopNativePlanningBackend(inventory, app.planning_profile, solver,
                                                 app.repository_root, core_module=core)
    app = Application.from_repository(apps)
    solver = load_native_solver_profile(app.solver_profiles.grasp, app.solver_profiles.motion)
    urdf = (apps / app.planning_profile.gripper.urdf).resolve()
    models, records, passes, sources = {}, [], [], {}
    sampling = generation = gripper = None
    for stack in args.stack:
        sources[stack.name] = hashlib.sha256(stack.read_bytes()).hexdigest()
        for plan in StackRunStore.load_placement_plans(stack):
            if plan.result.status.value != 'success' and not args.include_failed:
                continue
            problem = plan.problem
            index_ids = {}
            for obj in (*problem.scene_objects, *(problem.pick_scene_objects or ()),
                        *(problem.place_scene_objects or ())):
                if index_ids.setdefault(obj.object_index, obj.object_id) != obj.object_id:
                    raise ValueError(f'{stack.name}: object indices disagree')
            if sorted(index_ids) != list(range(len(index_ids))):
                raise ValueError(f'{stack.name}: object indices are not contiguous')
            ids = [index_ids[i] for i in range(len(index_ids))]
            inventory = app.load_inventory(ids, {i: np.asarray(IDENTITY) for i in ids})
            backend = build_backend(app, inventory, solver)
            direct = backend.build_problem(problem).direct
            config = backend.config.direct
            # Mirror direct_grasps(): the direct worker count, and fallback
            # retreats as separate sampling calls.
            record_sampling = plain(config.grasp_sampling)
            record_sampling['worker_count'] = config.worker_count
            distances = [record_sampling['retreat_distance'],
                         *record_sampling['fallback_retreat_distances']]
            record_sampling['fallback_retreat_distances'] = []
            record_generation = plain(config.grasp_generation)
            record_gripper = gripper_record(direct.gripper, urdf, apps)
            for name, previous, value in (('sampling', sampling, record_sampling),
                                          ('generation', generation, record_generation),
                                          ('gripper', gripper, record_gripper)):
                if previous is not None and previous != value:
                    raise ValueError(f'{stack.name}: {name} differs between records')
            sampling, generation, gripper = record_sampling, record_generation, record_gripper
            phases = [direct.pick, direct.place]
            for phase in phases:
                for body in phase.scene.snapshot.bodies:
                    value = model_record(body.model)
                    if models.setdefault(value['id'], value) != value:
                        raise ValueError(f'model {value["id"]} differs between records')
            record = len(records)
            records.append({'stack': stack.name, 'step': plan.step, 'attempt': plan.attempt,
                            'object_id': problem.action.object_id,
                            'native_timings': plain(dict(plan.result.diagnostics.get(
                                'native_timings', {}))),
                            'phases': [phase_record(phase) for phase in phases]})
            grasp_problem = core.GraspSamplingProblem(phases, direct.gripper)
            for retreat, distance in enumerate(distances):
                config_pass = restore(core.GraspSamplingConfig(),
                                      dict(sampling, retreat_distance=distance))
                seeds = core.generate_grasp_seeds(grasp_problem, config_pass)
                passes.append({'record': record, 'retreat': retreat, 'retreat_distance': distance,
                               'seed_status': seeds.status.name,
                               'rejected_width': seeds.rejected_width,
                               'rejected_clearance': seeds.rejected_clearance,
                               'seeds': [seed_record(seed) for seed in seeds.seeds]})
    if not passes:
        raise RuntimeError('capture found no placement plans')
    workload = {'schema': 1, 'platform': args.platform, 'native': native_identity(),
                'source': {'core': fingerprint(ROOT), 'apps': fingerprint(apps), 'stacks': sources},
                'sampling': sampling, 'generation': generation, 'gripper': gripper,
                'models': list(models.values()), 'records': records, 'passes': passes}
    # References come from the frozen, reconstructed inputs that replay uses.
    # Refinement is independent per seed, so the worker count does not matter.
    with tempfile.TemporaryDirectory() as directory:
        prepared = prepare(workload, Path(directory))
        for spec, (problem, seeds, config) in zip(passes, prepared['passes']):
            spec['reference'] = [None if c is None else finite_json(plain(c)) for c in
                                 core.refine_grasp_seeds(problem, seeds, config,
                                                         prepared['generation'])]
    write_json(args.output, workload)
    print(json.dumps({'output': str(args.output), 'records': len(records), 'passes': len(passes),
                      'seeds': sum(len(p['seeds']) for p in passes)}))


def body_nodes(geometry):
    """DSF nodes in the body frame, one row per node."""
    x, y, z, w = geometry['body_from_geometry'][3:]
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    nodes = rotation @ np.asarray(geometry['nodes'], dtype=float)
    return (nodes + np.asarray(geometry['body_from_geometry'][:3])[:, None]).T


def check_model(model, spec):
    """Compare every captured geometry field; numeric arrays to 1e-12."""
    rebuilt = [plain(g) for g in model.geometries]
    if len(rebuilt) != len(spec['geometries']):
        raise ValueError(f'model {spec["id"]} geometry count changed on rebuild')
    for actual, expected in zip(rebuilt, spec['geometries']):
        for key, value in expected.items():
            if isinstance(value, list):
                np.testing.assert_allclose(actual[key], value, rtol=0, atol=1e-12,
                                           err_msg=f'model {spec["id"]} {key}')
            elif actual[key] != value:
                raise ValueError(f'model {spec["id"]} geometry {key} changed on rebuild')


def build_model(spec):
    geometries = spec['geometries']
    kinds = {g['type'] for g in geometries}
    if kinds == {'plane'} and len(geometries) == 1:
        model = core.BodyModel.plane(spec['id'], geometries[0]['friction'], geometries[0]['id'])
    elif kinds == {'dsf_vert'}:
        epsilons = {g['epsilon'] for g in geometries}
        if len(epsilons) != 1:
            raise ValueError(f'model {spec["id"]} has mixed DSF epsilons')
        inertia = np.asarray(spec['inertia'], dtype=float)
        if len(geometries) == 1:
            g = geometries[0]
            model = core.BodyModel.dsf(spec['id'], body_nodes(g), spec['mass'], inertia,
                                       g['friction'], g['sharpness'], g['epsilon'], g['id'])
        else:
            model = core.BodyModel.dsf_components(
                spec['id'], [body_nodes(g) for g in geometries], spec['mass'], inertia,
                [g['friction'] for g in geometries], [g['sharpness'] for g in geometries],
                epsilons.pop())
    else:
        raise ValueError(f'model {spec["id"]} has unsupported geometry types {sorted(kinds)}')
    check_model(model, spec)
    return model


def build_gripper(spec, directory):
    for relative, text in spec['files'].items():
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    urdf = core.load_urdf_model(str(directory / spec['urdf']))
    state = core.KinematicState(spec['frame_id'], urdf.kinematics)
    state.positions = np.asarray(spec['positions'], dtype=float)
    bodies = []
    for body in spec['collision_bodies']:
        model = urdf.body_model(body['link'])
        check_model(model, body['model'])
        bodies.append(core.GraspLinkBody(body['link'], body['entity'], model))
    contacts = [core.GraspContactGeometry(
        c['entity'], c['geometry'], core.GraspContactSide[c['side']],
        core.GraspContactType[c['type']], c['order'], c['enforce_contact'],
        c['contributes_force']) for c in spec['contact_geometries']]
    return core.GripperModel(
        state, spec['root_link'], np.asarray(spec['grasp_from_root'], dtype=float),
        np.asarray(spec['opening_offset'], dtype=float),
        np.asarray(spec['opening_direction'], dtype=float),
        opening_lower=spec['opening_lower'], opening_upper=spec['opening_upper'],
        collision_bodies=bodies, contact_geometries=contacts)


def build_phase(spec, models):
    bodies = [core.BodyInstance(b['id'], models[b['model_id']], np.asarray(b['pose'], dtype=float),
                                np.asarray(b['linear'], dtype=float),
                                np.asarray(b['angular'], dtype=float), core.Mobility[b['mobility']])
              for b in spec['bodies']]
    return core.PhaseScene(core.SceneSnapshot(spec['frame_id'], bodies), spec['entity_ids'],
                           spec['target_id'])


def prepare(workload, directory):
    if workload['schema'] != 1:
        raise ValueError('unsupported workload schema')
    gripper = build_gripper(workload['gripper'], directory)
    models = {m['id']: build_model(m) for m in workload['models']}
    problems = [core.GraspSamplingProblem([build_phase(p, models) for p in r['phases']], gripper)
                for r in workload['records']]
    passes = []
    for spec in workload['passes']:
        config = restore(core.GraspSamplingConfig(),
                         dict(workload['sampling'], retreat_distance=spec['retreat_distance']))
        config.max_candidates = 0
        seeds = [core.GraspSeed(core.Grasp(np.asarray(s['grasp']['frame_from_grasp'], dtype=float),
                                           s['grasp']['opening']),
                                np.asarray(s['contact_positive'], dtype=float),
                                np.asarray(s['contact_negative'], dtype=float))
                 for s in spec['seeds']]
        passes.append((problems[spec['record']], seeds, config))
    generation = restore(core.GraspGenerationConfig(), workload['generation'])
    return {'passes': passes, 'generation': generation}


def compare(actual, expected, path=''):
    """Exact comparison; every refinement must reproduce its reference bit for bit."""
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise AssertionError(f'result keys differ at {path}')
        for key in expected:
            compare(actual[key], expected[key], f'{path}/{key}')
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise AssertionError(f'result lengths differ at {path}')
        for index, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f'{path}/{index}')
    elif actual != expected:
        raise AssertionError(f'result differs at {path}: {actual!r} != {expected!r}')


def run(prepared, workers, profiled=False):
    rows = []
    begin = time.perf_counter()
    for problem, seeds, config in prepared['passes']:
        config.worker_count = workers
        start = time.perf_counter()
        if profiled:
            candidates, profile = core.refine_grasp_seeds_profiled(
                problem, seeds, config, prepared['generation'])
        else:
            candidates = core.refine_grasp_seeds(problem, seeds, config, prepared['generation'])
            profile = None
        rows.append((candidates, profile, time.perf_counter() - start))
    return time.perf_counter() - begin, rows


def validate(workload, rows):
    """Outside the timed interval: exact match against the frozen references."""
    for index, (spec, (candidates, _, _)) in enumerate(zip(workload['passes'], rows)):
        actual = [None if c is None else finite_json(plain(c)) for c in candidates]
        compare(actual, spec['reference'], f'/passes/{index}')


def summarize(workload, rows):
    seeds = [plain(s) for _, profile, _ in rows for s in profile.seeds]
    evaluations = sum(s['evaluations'] for s in seeds)
    seconds = {name: sum(s[name] for s in seeds) for name in (
        'kinematics_seconds', 'collision_seconds', 'force_seconds', 'evaluation_seconds',
        'solve_seconds')}
    seconds['assembly_seconds'] = seconds['evaluation_seconds'] - seconds['kinematics_seconds'] \
        - seconds['collision_seconds'] - seconds['force_seconds']
    feasible = [c is not None and not c.failure.code for candidates, _, _ in rows
                for c in candidates]
    passes = []
    for spec, (candidates, profile, elapsed) in zip(workload['passes'], rows):
        passes.append({'record': spec['record'], 'retreat': spec['retreat'],
                       'seeds': len(spec['seeds']), 'serial_seconds': elapsed,
                       'feasible': sum(c is not None and not c.failure.code for c in candidates),
                       'max_tr_iters': max((s.tr_iters for s in profile.seeds), default=0)})
    return {'seeds': len(seeds), 'feasible_seeds': sum(feasible), 'evaluations': evaluations,
            'geometry_pairs': sum(s['geometry_pairs'] for s in seeds),
            'culled_pairs': sum(s.get('culled_pairs', 0) for s in seeds),
            'seconds': seconds,
            'fractions': {name: seconds[name] / seconds['evaluation_seconds'] for name in (
                'kinematics_seconds', 'collision_seconds', 'force_seconds', 'assembly_seconds')},
            'distributions': {
                'evaluations_per_seed': distribution([s['evaluations'] for s in seeds]),
                'alm_iters_per_seed': distribution([s['alm_iters'] for s in seeds]),
                'tr_iters_per_seed': distribution([s['tr_iters'] for s in seeds]),
                'geometry_pairs_per_evaluation': distribution(
                    [s['geometry_pairs'] / s['evaluations'] for s in seeds if s['evaluations']]),
                'force_newton_iters_per_evaluation': distribution(
                    [s['force_newton_iters'] / s['evaluations'] for s in seeds if s['evaluations']]),
                'force_evaluations_per_evaluation': distribution(
                    [s['force_evaluations'] / s['evaluations'] for s in seeds if s['evaluations']]),
                'seconds_per_evaluation': distribution(
                    [s['evaluation_seconds'] / s['evaluations'] for s in seeds if s['evaluations']]),
                'solve_seconds': distribution([s['solve_seconds'] for s in seeds])},
            'passes': passes}


def replay(args):
    workload = read_json(args.input)
    with tempfile.TemporaryDirectory() as directory:
        started = time.perf_counter()
        prepared = prepare(workload, Path(directory))
        setup_seconds = time.perf_counter() - started
        counts = args.workers or [1, workload['sampling']['worker_count']]
        modes = []
        for threads in dict.fromkeys(counts):
            # Warm code and pages, then time independent full replays.
            _, rows = run(prepared, threads)
            validate(workload, rows)
            runs = []
            for _ in range(args.repeats):
                elapsed, rows = run(prepared, threads)
                validate(workload, rows)
                runs.append({'wall_seconds': elapsed,
                             'pass_seconds': [seconds for _, _, seconds in rows]})
            modes.append({'workers': threads, 'runs': runs,
                          'wall_seconds': distribution([r['wall_seconds'] for r in runs])})
        # Per-seed profiles do not depend on the worker count.
        _, rows = run(prepared, max(counts), profiled=True)
        validate(workload, rows)
    seeds = sum(len(p['seeds']) for p in workload['passes'])
    report = {'schema': 1, 'workload': args.input.name,
        'workload_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
        'source': fingerprint(ROOT), 'platform': platform.platform(),
        'processor': next((line.split(':', 1)[1].strip() for line in
                           Path('/proc/cpuinfo').read_text().splitlines()
                           if line.startswith('model name')), platform.processor()),
        'cpu_count': os.cpu_count(), 'affinity_count': len(os.sched_getaffinity(0)),
        'python': sys.version, 'native': native_identity(),
        'thread_environment': {k: os.environ.get(k) for k in
                               ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
        'setup_seconds_excluded': setup_seconds, 'passes': len(workload['passes']),
        'seeds': seeds,
        'timing_scope': 'Prepared frozen seeds; native refinement of every pass in order, with '
                        'max_candidates disabled. Model, scene and gripper construction and '
                        'result validation excluded. The profile comes from a separate run.',
        'baseline': modes, 'profile': summarize(workload, rows),
        'native_timings': [r['native_timings'] for r in workload['records']]}
    write_json(args.output, report)
    print(json.dumps({k: report[k] for k in ('workload', 'passes', 'seeds')}
                     | {'wall_seconds': {m['workers']: m['wall_seconds']['p50'] for m in modes},
                        'fractions': report['profile']['fractions']}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    cap = commands.add_parser('capture')
    cap.add_argument('--apps', type=Path, default=ROOT.parent / 'stacking-apps')
    cap.add_argument('--platform', choices=('tabletop', 'excavator'), required=True)
    cap.add_argument('--stack', type=Path, nargs='+', required=True,
                     help='stacking-apps run files with placement_plan records')
    cap.add_argument('--include-failed', action='store_true',
                     help='also capture placement plans that did not succeed')
    cap.add_argument('--output', type=Path, required=True)
    cap.set_defaults(function=capture)
    rep = commands.add_parser('replay')
    rep.add_argument('--input', type=Path, required=True)
    rep.add_argument('--workers', type=int, nargs='+',
                     help='Worker counts to time. Default: 1 and the captured direct count')
    rep.add_argument('--repeats', type=int, default=3)
    rep.add_argument('--output', type=Path, required=True)
    rep.set_defaults(function=replay)
    args = parser.parse_args()
    if getattr(args, 'repeats', 1) <= 0 or any(w <= 0 for w in getattr(args, 'workers', None) or []):
        parser.error('repeats and workers must be positive')
    if args.output.exists():
        parser.error('output already exists; choose a new path')
    args.function(args)


if __name__ == '__main__':
    main()
