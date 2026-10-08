"""Step 3a go/no-go: one batched GPU query round for frozen grasp lanes.

Every seed of a frozen grasp_workload pass is a lane. At the seed grasps and
at the reference final grasps, the hand/obstacle pairs that zero-multiplier
culling keeps, plus every hand/target pair, are evaluated in one
CudaWorkspace.evaluate call: DSF pairs as contact queries and planes as ground
queries. The CPU estimate for the same round uses a grasp_workload replay
report whose profile ran with all workers busy: its narrow-phase seconds per
call, divided by that worker count.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import stacking_core as core

import grasp_workload as workload
from posegen_workload import distribution, read_json, write_json

CULL_TOLERANCE = 1e-9


def rotation(pose):
    x, y, z, w = pose[3:]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quaternion_product(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def compose(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.r_[a[:3] + rotation(a) @ b[:3], quaternion_product(a[3:], b[3:])]


def inverse(a):
    a = np.asarray(a, dtype=float)
    conjugate = np.r_[-a[3:6], a[6]]
    return np.r_[-(rotation(np.r_[0., 0., 0., conjugate]) @ a[:3]), conjugate]


def hand_poses(gripper, frame_from_grasp, opening):
    state = core.KinematicState(gripper.state.frame_id, gripper.state.model)
    state.set_positions(gripper.opening_offset + opening * gripper.opening_direction)
    state.set_frame_from_root(gripper.root_link, compose(frame_from_grasp, gripper.grasp_from_root))
    return [state.link_pose(body.link) for body in gripper.collision_bodies]


def world_box(body_pose, geometry):
    """Center and half extent of the frame-space box around local bounds."""
    frame_from_geometry = compose(body_pose, geometry['body_from_geometry'])
    lower, upper = np.asarray(geometry['bounds_min']), np.asarray(geometry['bounds_max'])
    R = rotation(frame_from_geometry)
    return R @ (0.5 * (lower + upper)) + frame_from_geometry[:3], np.abs(R) @ (0.5 * (upper - lower))


def plane(body_pose, geometry):
    frame_from_geometry = compose(body_pose, geometry['body_from_geometry'])
    normal = rotation(frame_from_geometry)[:, 2]
    return normal, float(normal @ frame_from_geometry[:3])


def keep(box, other, margin):
    """bounds_may_intersect for a DSF box against a DSF box or a plane."""
    center, extent = box
    if other[0] == 'plane':
        normal, bound = other[1]
        return normal @ center - bound <= np.abs(normal) @ extent + margin + 1e-12
    other_center, other_extent = other[1]
    return bool(np.all(np.abs(center - other_center) <= extent + other_extent + margin))


def round_queries(problem, gripper, grasps, config):
    """Jobs per (lane, phase) with their body and geometry counts, and the
    surviving queries of one round."""
    models = [body.body_model for body in gripper.collision_bodies]
    entities = [body.entity for body in gripper.collision_bodies]
    lower = hand_poses(gripper, np.r_[0., 0., 0., 0., 0., 0., 1.], gripper.opening_lower)
    upper = hand_poses(gripper, np.r_[0., 0., 0., 0., 0., 0., 1.], gripper.opening_upper)
    moving = [not np.allclose(a, b) for a, b in zip(lower, upper)]
    ref = problem.phases[0].scene.snapshot
    ref_target = next(b for b in ref.bodies if b.id == problem.phases[0].target_id).pose
    items, sizes, queries = [], [], []
    for lane, grasp in enumerate(grasps):
        for index, phase in enumerate(problem.phases):
            scene = phase.scene.snapshot
            bodies = list(scene.bodies)
            target = next(b for b in bodies if b.id == phase.target_id)
            local = compose(compose(target.pose, inverse(ref_target)), grasp.frame_from_grasp)
            closed = hand_poses(gripper, local, grasp.opening)
            opened = hand_poses(gripper, local, gripper.opening_upper)
            hands = [(e, m, p) for e, m, p in zip(entities, models, closed)]
            hands += [(e + 100000, m, p) for e, m, p, move in
                      zip(entities, models, opened, moving) if move]
            job = len(items)
            hand_index = len(bodies)
            bodies += [core.BodyInstance(e, m, p, mobility=core.Mobility.KINEMATIC)
                       for e, m, p in hands]
            items.append(core.CudaSceneItem(job, core.SceneView(
                core.SceneSnapshot(scene.frame_id, bodies), [b.id for b in bodies])))
            sizes.append((len(bodies), sum(b.model.geometry_count for b in bodies)))
            others = []
            for body_index, body in enumerate(bodies[:hand_index]):
                for geometry_index, geometry in enumerate(body.model.geometries):
                    shape = ('plane', plane(body.pose, geometry)) if geometry['type'] == 'plane' \
                        else ('box', world_box(body.pose, geometry))
                    others.append((body_index, geometry_index, body.id == phase.target_id, shape))
            for offset, (entity, model, pose) in enumerate(hands):
                first = hand_index + offset
                for geometry_index, geometry in enumerate(model.geometries):
                    box = world_box(pose, geometry)
                    for second, other_index, is_target, shape in others:
                        if is_target:
                            if index != 0 or entity >= 100000:
                                continue
                        elif not keep(box, shape, (config.plane_separate_margin
                                                   if shape[0] == 'plane'
                                                   else config.separate_margin) + CULL_TOLERANCE):
                            continue
                        q = core.CudaQuery()
                        q.job, q.first, q.second = job, first, second
                        q.geometry_first, q.geometry_second = geometry_index, other_index
                        if shape[0] == 'plane':
                            q.kind = core.CudaQueryKind.ground
                            q.second, q.geometry_second = first, geometry_index
                            q.direction, q.bound = shape[1]
                        else:
                            q.kind = core.CudaQueryKind.contact
                        queries.append(q)
    return items, sizes, queries


def measure(items, sizes, queries, repeats):
    capacity = core.CudaCapacity()
    capacity.batch = len(items)
    capacity.bodies = max(bodies for bodies, _ in sizes)
    capacity.geometries = max(geometries for _, geometries in sizes)
    capacity.pairs = max(np.bincount([q.job for q in queries], minlength=len(items)))
    capacity.contacts = capacity.incidences = 1
    context = core.CudaContext()
    workspace = context.create_workspace(capacity)
    start = time.perf_counter()
    jobs = workspace.upload(items)
    upload = time.perf_counter() - start
    if not all(job.status == core.CudaStatus.ready for job in jobs):
        raise RuntimeError('a grasp job failed to upload')
    for _ in range(2):
        results = workspace.evaluate(queries)
    seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        results = workspace.evaluate(queries)
        seconds.append(time.perf_counter() - start)
    failed = sum(r.status != core.CudaQueryStatus.success or
                 r.termination != core.CudaTermination.converged for r in results)
    return {'upload_seconds': upload, 'round_seconds': float(np.median(seconds)),
            'failed_queries': int(failed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True,
                        help='grasp_workload replay report of the CPU code to compare')
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; choose a new path')
    data = read_json(args.input)
    report = read_json(args.report)
    profile = report['profile']
    call = profile['seconds']['collision_seconds'] / profile['geometry_pairs']
    workers = max(m['workers'] for m in report['baseline'])
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        prepared = workload.prepare(data, Path(directory))
        for index, (spec, (problem, seeds, _)) in enumerate(zip(data['passes'], prepared['passes'])):
            finals = [core.Grasp(np.asarray(c['grasp']['frame_from_grasp'], dtype=float),
                                 c['grasp']['opening'])
                      for c in spec['reference'] if c is not None]
            for name, grasps in (('seed', [s.grasp for s in seeds]), ('final', finals)):
                if not grasps:
                    continue
                items, sizes, queries = round_queries(problem, problem.gripper, grasps,
                                                      prepared['generation'])
                gpu = measure(items, sizes, queries, args.repeats)
                cpu = len(queries) * call / workers
                rows.append({'pass': index, 'grasps': name, 'lanes': len(grasps),
                             'queries': len(queries),
                             'ground_queries': sum(q.kind == core.CudaQueryKind.ground
                                                   for q in queries),
                             **gpu, 'cpu_round_seconds': cpu,
                             'speedup': cpu / gpu['round_seconds']})
                print(json.dumps(rows[-1]))
    result = {'workload': args.input.name, 'report': args.report.name,
              'cpu_seconds_per_call': call, 'cpu_workers': workers,
              'speedup': distribution([r['speedup'] for r in rows]),
              'queries_per_round': distribution([r['queries'] for r in rows]),
              'rounds': rows}
    write_json(args.output, result)
    print(json.dumps({k: result[k] for k in ('cpu_seconds_per_call', 'speedup',
                                             'queries_per_round')}))


if __name__ == '__main__':
    main()
