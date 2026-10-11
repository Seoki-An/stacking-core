"""Capture every motion call of stacking-apps placement plans, then replay them.

Capture rebuilds each placement plan's native pick-and-place problem with the
app's own backend and solver profile, runs solve_pick_place_traced, and
freezes every motion call it made: rejected candidates, approach-scale
retries and regrasp legs included. The excavator mirrors the app's handoff
position retries. Replay needs only NumPy and stacking_core; it checks every
call bit for bit against its captured result.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time

import numpy as np
import stacking_core as core

from grasp_workload import (IDENTITY, build_model, finite_json, model_record, restore,
                            urdf_files)
from posegen_workload import (distribution, fingerprint, native_identity, plain, read_json,
                              write_json)

ROOT = Path(__file__).resolve().parents[1]
EXCAVATOR_JOINTS = ('upper_body_joint', 'boom_joint', 'arm_joint', 'bucket_joint',
                    'tilt_joint', 'rotate_joint')


def scene_record(view, models):
    snapshot = view.snapshot
    for body in snapshot.bodies:
        value = model_record(body.model)
        if models.setdefault(value['id'], value) != value:
            raise ValueError(f'model {value["id"]} differs between scenes')
    return {'frame_id': snapshot.frame_id, 'entity_ids': list(view.entity_ids),
            'bodies': [{'id': b.id, 'model_id': b.model_id, 'pose': plain(b.pose),
                        'linear': plain(b.linear), 'angular': plain(b.angular),
                        'mobility': b.mobility.name} for b in snapshot.bodies]}


def goal_record(goal):
    if isinstance(goal, core.JointGoal):
        return {'joint': plain(goal.positions), 'preserve_branch': goal.preserve_branch}
    return {'link': goal.link, 'frame_from_link': plain(goal.frame_from_link)}


def robot_record(robot):
    """The parts of a motion robot that every call shares."""
    model = robot.initial_state.model
    return {'frame_id': robot.initial_state.frame_id, 'tool_link': robot.tool_link,
            'link_from_tool': plain(robot.link_from_tool),
            'roots': [[root, plain(robot.initial_state.frame_from_root(root))]
                      for root in model.roots],
            'collision_bodies': [[b.link, b.entity] for b in robot.collision_bodies],
            'self_collision_pairs': [[p.first, p.second] for p in robot.self_collision_pairs]}


def interned(table, index, value):
    key = json.dumps(value, sort_keys=True)
    if key not in index:
        index[key] = len(table)
        table.append(value)
    return index[key]


def retry_handoff(result):
    """The excavator app's rule: only regrasp failures that a new handoff may fix."""
    code = result.failure.code
    return (result.failure.retryable and 'regrasp' in code
            and not any(part in code for part in ('place', 'pick', 'regrasp_b_grasp_generation')))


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
    urdf = (apps / app.planning_profile.robot.urdf).resolve()
    models, scenes, scene_index, configs, config_index = {}, [], {}, [], {}
    requests, calls, sources = [], [], {}
    robot = excavator_ik = None
    for stack in args.stack:
        sources[stack.name] = hashlib.sha256(stack.read_bytes()).hexdigest()
        for plan in StackRunStore.load_placement_plans(stack):
            if plan.result.status.value != 'success' and not args.include_failed:
                continue
            problem = plan.problem
            index_ids = {}
            for obj in (*problem.scene_objects, *(problem.pick_scene_objects or ()),
                        *(problem.place_scene_objects or ())):
                index_ids.setdefault(obj.object_index, obj.object_id)
            ids = [index_ids[i] for i in range(len(index_ids))]
            inventory = app.load_inventory(ids, {i: np.asarray(IDENTITY) for i in ids})
            backend = build_backend(app, inventory, solver)
            base = backend.robot if args.platform == 'excavator' else backend.build_problem(
                problem).direct.robot
            value = robot_record(base)
            if robot is not None and robot != value:
                raise ValueError(f'{stack.name}: the motion robot differs between records')
            robot = value
            if args.platform == 'excavator':
                state = base.initial_state
                model = state.model
                end = np.asarray(state.link_pose(model.find_link('cs_rotate')))
                tool = np.asarray(state.link_pose(base.tool_link))
                from stacking_common.planning.frames import compose_poses, inverse_pose
                excavator_ik = {'joints': list(EXCAVATOR_JOINTS), 'end_link': 'cs_rotate',
                                'end_from_tool': plain(compose_poses(inverse_pose(end), tool))}
                handoffs = [None, *backend.settings.handoff_positions[1:]]
            else:
                handoffs = [None]
            for attempt, handoff in enumerate(handoffs):
                native = (backend.build_problem(problem, handoff) if args.platform == 'excavator'
                          else backend.build_problem(problem))
                start = time.perf_counter()
                result, trace = core.solve_pick_place_traced(native, backend.config)
                elapsed = time.perf_counter() - start
                request = len(requests)
                for call in trace:
                    grasped = isinstance(call.problem, core.GraspedMotionProblem)
                    motion = call.problem
                    if robot_record(motion.robot) != robot:
                        raise ValueError('a motion call changed the shared robot')
                    calls.append({
                        'request': request, 'planner': call.planner.name,
                        'candidate': call.candidate, 'handoff': call.handoff,
                        'scale': call.scale, 'stage': call.stage.name,
                        'mode': 'grasped' if grasped else 'free',
                        'scene': interned(scenes, scene_index, scene_record(motion.scene, models)),
                        'positions': plain(motion.robot.initial_state.positions),
                        'gripper_opening': motion.robot.gripper_opening,
                        'attachment': ({'body': motion.attachment.body,
                                        'link': motion.attachment.link,
                                        'link_from_body': plain(motion.attachment.link_from_body)}
                                       if grasped else None),
                        'waypoints': [{'goal': goal_record(w.goal), 'steps': w.steps}
                                      for w in motion.waypoints],
                        'config': interned(configs, config_index, plain(call.config)),
                        'captured': finite_json(plain(call.result)),
                        'captured_profile': plain(call.profile)})
                requests.append({'stack': stack.name, 'step': plan.step, 'attempt': plan.attempt,
                                 'object_id': problem.action.object_id, 'handoff_attempt': attempt,
                                 'status': result.status.name, 'failure': result.failure.code,
                                 'seconds': elapsed, 'timings': plain(result.timings),
                                 'calls': sum(c['request'] == request for c in calls)})
                print(json.dumps({k: requests[-1][k] for k in (
                    'stack', 'step', 'handoff_attempt', 'status', 'seconds', 'calls')}), flush=True)
                if result.status == core.SolveStatus.SUCCESS or not retry_handoff(result):
                    break
    if not calls:
        raise RuntimeError('capture found no motion calls')
    workload = {'schema': 1, 'platform': args.platform, 'native': native_identity(),
                'source': {'core': fingerprint(ROOT), 'apps': fingerprint(apps), 'stacks': sources},
                'robot': {'urdf': str(urdf.relative_to(apps)), 'files': urdf_files(urdf, apps),
                          **robot, 'excavator_ik': excavator_ik},
                'models': list(models.values()), 'scenes': scenes, 'configs': configs,
                'requests': requests, 'calls': calls}
    add_references(workload)
    write_json(args.output, workload)
    print(json.dumps({'output': str(args.output), 'requests': len(requests), 'calls': len(calls),
                      'scenes': len(scenes)}))


def add_references(workload):
    """References come from the frozen, reconstructed inputs that replay uses:
    rebuilding a pose renormalizes its quaternion, so a captured result can
    differ from its replay in the last bits."""
    with tempfile.TemporaryDirectory() as directory:
        prepared = prepare(workload, Path(directory))
        _, results = run(workload, prepared, 20)
    differ = 0
    for call, (result, _) in zip(workload['calls'], results):
        call['reference'] = finite_json(plain(result))
        same = [s['robot']['positions'] for s in call['reference']['trajectory']['samples']] == [
            s['robot']['positions'] for s in call['captured']['trajectory']['samples']]
        differ += not same or call['reference']['status'] != call['captured']['status']
    workload['captured_path_differences'] = differ


def prepare(workload, directory):
    """Native problems and configs for every call, in corpus order."""
    if workload['schema'] != 1:
        raise ValueError('unsupported workload schema')
    spec = workload['robot']
    for name, text in spec['files'].items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    urdf = core.load_urdf_model(str(directory / spec['urdf']))
    model = urdf.kinematics
    bodies = [core.MotionLinkBody(link, entity, urdf.body_model(link))
              for link, entity in spec['collision_bodies']]
    pairs = [core.CollisionBodyPair(first, second) for first, second in spec['self_collision_pairs']]
    models = {m['id']: build_model(m) for m in workload['models']}
    scenes = []
    for scene in workload['scenes']:
        snapshot = core.SceneSnapshot(scene['frame_id'], [
            core.BodyInstance(b['id'], models[b['model_id']], np.asarray(b['pose'], dtype=float),
                              np.asarray(b['linear'], dtype=float),
                              np.asarray(b['angular'], dtype=float), core.Mobility[b['mobility']])
            for b in scene['bodies']])
        scenes.append(core.SceneView(snapshot, scene['entity_ids']))
    configs = [restore(core.MotionPlanningConfig(), c) for c in workload['configs']]

    def robot_at(call):
        state = core.KinematicState(spec['frame_id'], model)
        for root, pose in spec['roots']:
            state.set_frame_from_root(root, np.asarray(pose, dtype=float))
        state.positions = np.asarray(call['positions'], dtype=float)
        robot = core.MotionRobot(state, spec['tool_link'], np.asarray(spec['link_from_tool']),
                                 gripper_opening=call['gripper_opening'],
                                 collision_bodies=bodies, self_collision_pairs=pairs)
        if spec['excavator_ik'] is not None:
            ik = spec['excavator_ik']
            core.configure_excavator_ik(robot, ik['joints'], ik['end_link'],
                                        np.asarray(ik['end_from_tool'], dtype=float))
        return robot

    def waypoint(value):
        goal = value['goal']
        if 'joint' in goal:
            native = core.JointGoal(np.asarray(goal['joint'], dtype=float), goal['preserve_branch'])
        else:
            native = core.LinkPoseGoal(goal['link'], np.asarray(goal['frame_from_link'], dtype=float))
        return core.MotionWaypoint(native, value['steps'])

    prepared = []
    for call in workload['calls']:
        scene, robot = scenes[call['scene']], robot_at(call)
        waypoints = [waypoint(w) for w in call['waypoints']]
        if call['mode'] == 'grasped':
            a = call['attachment']
            problem = core.GraspedMotionProblem(
                scene, robot, core.Attachment(a['body'], a['link'],
                                              np.asarray(a['link_from_body'], dtype=float)),
                waypoints)
        else:
            problem = core.FreeMotionProblem(scene, robot, waypoints)
        prepared.append((problem, configs[call['config']]))
    return prepared


def solve(problem, config):
    if isinstance(problem, core.GraspedMotionProblem):
        return core.solve_grasped_motion_profiled(problem, config)
    return core.solve_free_motion_profiled(problem, config)


def check(workload, index, result):
    if finite_json(plain(result)) != workload['calls'][index]['reference']:
        raise AssertionError(f'motion call {index} no longer reproduces its capture')


def chains(workload):
    """Calls grouped as solve_pick_place runs them: per request, each planner
    invocation (a handoff pose for regrasp) runs its candidates' chains in
    parallel, and a chain's calls in order."""
    groups = defaultdict(lambda: defaultdict(list))
    for index, call in enumerate(workload['calls']):
        leg = call['stage'] in ('HANDOFF_APPROACH', 'HANDOFF_PICK') or (
            call['planner'] == 'REGRASP' and call['stage'] in ('PLACE_APPROACH', 'PLACE_RETREAT'))
        groups[(call['request'], call['planner'], call['handoff'])][(call['candidate'], leg)].append(
            index)
    return [list(group.values()) for group in groups.values()]


def run(workload, prepared, workers):
    """Wall seconds of a replay with workers threads, and every result."""
    results = [None] * len(prepared)

    def chain(indices):
        for i in indices:
            results[i] = solve(*prepared[i])

    begin = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for group in chains(workload):
            list(pool.map(chain, group))
    return time.perf_counter() - begin, results


def summarize(workload, results):
    profiles = [plain(profile) for _, profile in results]
    calls = workload['calls']
    seconds = {name: sum(p[name] for p in profiles) for name in (
        'seconds', 'kinematics_seconds', 'collision_seconds', 'ik_seconds')}
    seconds['other_seconds'] = (seconds['seconds'] - seconds['kinematics_seconds']
                                - seconds['collision_seconds'] - seconds['ik_seconds'])
    by_mode = defaultdict(lambda: defaultdict(float))
    for call, p in zip(calls, profiles):
        row = by_mode[call['mode']]
        row['calls'] += 1
        for name in ('seconds', 'evaluations', 'geometry_pairs'):
            row[name] += p[name]
    return {'calls': len(calls), 'seconds': seconds,
            'fractions': {k: v / seconds['seconds'] for k, v in seconds.items() if k != 'seconds'},
            'evaluations': sum(p['evaluations'] for p in profiles),
            'geometry_pairs': sum(p['geometry_pairs'] for p in profiles),
            'culled_pairs': sum(p.get('culled_pairs', 0) for p in profiles),
            'by_mode': {k: dict(v) for k, v in by_mode.items()},
            'distributions': {
                'seconds_per_call': distribution([p['seconds'] for p in profiles]),
                'evaluations_per_call': distribution([p['evaluations'] for p in profiles]),
                'alm_rounds_per_call': distribution([p['alm_rounds'] for p in profiles]),
                'geometry_pairs_per_evaluation': distribution(
                    [p['geometry_pairs'] / p['evaluations'] for p in profiles if p['evaluations']]),
                'seconds_per_evaluation': distribution(
                    [p['seconds'] / p['evaluations'] for p in profiles if p['evaluations']]),
                'samples_per_call': distribution(
                    [sum(w['steps'] for w in c['waypoints']) for c in calls])}}


def replay(args):
    workload = read_json(args.input)
    with tempfile.TemporaryDirectory() as directory:
        prepared = prepare(workload, Path(directory))
        counts = args.workers or [1, 20]
        modes = []
        for workers in dict.fromkeys(counts):
            _, results = run(workload, prepared, workers)  # warmup
            runs = []
            for _ in range(args.repeats):
                elapsed, results = run(workload, prepared, workers)
                for index, (result, _) in enumerate(results):
                    check(workload, index, result)
                runs.append(elapsed)
            modes.append({'workers': workers, 'wall_seconds': distribution(runs), 'samples': runs})
    report = {'schema': 1, 'workload': args.input.name,
              'workload_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
              'source': fingerprint(ROOT), 'native': native_identity(),
              'platform': platform.platform(), 'cpu_count': os.cpu_count(),
              'requests': len(workload['requests']), 'calls': len(workload['calls']),
              'timing_scope': 'Prepared frozen motion calls. Each request runs its planner '
                              'invocations in order; an invocation runs its candidate chains on '
                              'the worker threads and each chain in order, as solve_pick_place '
                              'does. Results are checked bit for bit after timing.',
              'baseline': modes, 'profile': summarize(workload, results),
              'captured_request_seconds': [r['seconds'] for r in workload['requests']]}
    write_json(args.output, report)
    print(json.dumps({'workload': args.input.name, 'calls': report['calls'],
                      'wall_seconds': {m['workers']: round(m['wall_seconds']['p50'], 3)
                                       for m in modes},
                      'fractions': report['profile']['fractions']}))


def run_gpu(workload, prepared, solver):
    """Wall seconds of a GPU replay, every result, and summed solver profiles.
    Each planner invocation batches the k-th call of all its candidate
    chains, as the batched direct and regrasp algorithms batch a stage."""
    results = [None] * len(prepared)
    totals = defaultdict(float)
    begin = time.perf_counter()
    for group in chains(workload):
        for k in range(max(len(chain) for chain in group)):
            indices = [chain[k] for chain in group if len(chain) > k]
            batch, profile = solver.solve_profiled(
                [core.MotionRequest(*prepared[i]) for i in indices])
            for i, result in zip(indices, batch):
                results[i] = result
            totals['batches'] += 1
            for name in ('rounds', 'fallback_segments', 'cpu_calls', 'host_seconds',
                         'device_seconds'):
                totals[name] += getattr(profile, name)
    return time.perf_counter() - begin, results, dict(totals)


def replay_gpu(args):
    workload = read_json(args.input)
    with tempfile.TemporaryDirectory() as directory:
        prepared = prepare(workload, Path(directory))
        solver = core.CudaMotionSolver()
        run_gpu(workload, prepared, solver)  # warmup
        runs = []
        for _ in range(args.repeats):
            elapsed, results, totals = run_gpu(workload, prepared, solver)
            runs.append(elapsed)
    agreement = Counter()
    for call, result in zip(workload['calls'], results):
        cpu = call['reference']['status'] == 'SUCCESS'
        gpu = result.status == core.SolveStatus.SUCCESS
        agreement[{(True, True): 'both_feasible', (False, False): 'both_infeasible',
                   (True, False): 'cpu_only', (False, True): 'gpu_only'}[(cpu, gpu)]] += 1
    report = {'schema': 1, 'workload': args.input.name,
              'workload_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
              'source': fingerprint(ROOT), 'native': native_identity(),
              'platform': platform.platform(), 'cpu_count': os.cpu_count(),
              'requests': len(workload['requests']), 'calls': len(workload['calls']),
              'timing_scope': 'Prepared frozen motion calls on CudaMotionSolver. Each request '
                              'runs its planner invocations in order; an invocation batches the '
                              'k-th call of all its candidate chains. Statuses are compared with '
                              'the CPU references; FP32 paths are not bitwise.',
              'wall_seconds': distribution(runs), 'samples': runs,
              'last_run': totals, 'status_agreement': dict(agreement)}
    write_json(args.output, report)
    print(json.dumps({'workload': args.input.name, 'calls': report['calls'],
                      'wall_seconds': round(report['wall_seconds']['p50'], 3),
                      'status_agreement': report['status_agreement'], 'last_run': totals}))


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
    rep.add_argument('--workers', type=int, nargs='+', help='Default: 1 and 20')
    rep.add_argument('--repeats', type=int, default=3)
    rep.add_argument('--output', type=Path, required=True)
    rep.set_defaults(function=replay)
    gpu = commands.add_parser('replay-gpu')
    gpu.add_argument('--input', type=Path, required=True)
    gpu.add_argument('--repeats', type=int, default=3)
    gpu.add_argument('--output', type=Path, required=True)
    gpu.set_defaults(function=replay_gpu)
    args = parser.parse_args()
    if getattr(args, 'repeats', 1) <= 0 or any(w <= 0 for w in getattr(args, 'workers', None) or []):
        parser.error('repeats and workers must be positive')
    if args.output.exists():
        parser.error('output already exists; choose a new path')
    args.function(args)


if __name__ == '__main__':
    main()
