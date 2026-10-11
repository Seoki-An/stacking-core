"""Time solve_pick_place on stacking-apps placement plans in CPU and GPU mode.

GPU mode is configure_cuda_pick_place: direct and regrasp planning run their
batched algorithms with grasp seed refinement, grasp simulation, grasp
recovery and motion as GPU batches. Both modes use the app's configuration
unchanged, so grasp sampling shuffles its seeds and outcomes are compared per
mode, not bit for bit.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import stacking_core as core

from grasp_workload import IDENTITY
from posegen_workload import fingerprint, native_identity, write_json

ROOT = Path(__file__).resolve().parents[1]


def backends(apps, platform_name):
    for rel in ('packages/stacking-common/src', f'apps/{platform_name}/src'):
        sys.path.insert(0, str(apps / rel))
    from stacking_common.profiles.native import load_native_solver_profile
    if platform_name == 'excavator':
        from stacking_excavator import ExcavatorApplication
        from stacking_excavator.planning.native import ExcavatorNativePlanningBackend
        app = ExcavatorApplication.from_repository(apps)
        solver = load_native_solver_profile(app.solver_profiles.grasp, app.solver_profiles.motion)
        return app, lambda inventory: ExcavatorNativePlanningBackend(
            app, inventory, solver, core_module=core)
    from stacking_tabletop import TabletopApplication
    from stacking_tabletop.planning.native import TabletopNativePlanningBackend
    app = TabletopApplication.from_repository(apps)
    solver = load_native_solver_profile(app.solver_profiles.grasp, app.solver_profiles.motion)
    return app, lambda inventory: TabletopNativePlanningBackend(
        inventory, app.planning_profile, solver, app.repository_root, core_module=core)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apps', type=Path, default=ROOT.parent / 'stacking-apps')
    parser.add_argument('--platform', choices=('tabletop', 'excavator'), required=True)
    parser.add_argument('--stack', type=Path, nargs='+', required=True,
                        help='stacking-apps run files with placement_plan records')
    parser.add_argument('--limit', type=int, default=0, help='plans per stack; 0 for all')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; choose a new path')

    app, make_backend = backends(args.apps, args.platform)
    from stacking_common.artifacts.run_document import StackRunStore
    rows = []
    for stack in args.stack:
        plans = list(StackRunStore.load_placement_plans(stack))
        for plan in plans[:args.limit or None]:
            problem = plan.problem
            index_ids = {}
            for obj in (*problem.scene_objects, *(problem.pick_scene_objects or ()),
                        *(problem.place_scene_objects or ())):
                index_ids.setdefault(obj.object_index, obj.object_id)
            ids = [index_ids[i] for i in range(len(index_ids))]
            inventory = app.load_inventory(ids, {i: np.asarray(IDENTITY) for i in ids})
            backend = make_backend(inventory)
            native = backend.build_problem(problem)
            row = {'stack': stack.name, 'step': plan.step, 'modes': {}}
            for mode in ('cpu', 'gpu'):
                config = backend.config
                if mode == 'gpu':
                    core.configure_cuda_pick_place(config, args.device)
                begin = time.perf_counter()
                result = core.solve_pick_place(native, config)
                t = result.timings
                row['modes'][mode] = {
                    'status': result.status.name, 'failure': result.failure.code,
                    'seconds': time.perf_counter() - begin,
                    'score': result.candidates[0].score if result.candidates else None,
                    'grasp_generation_seconds': t.grasp_generation_seconds,
                    'grasp_ik_seconds': t.grasp_ik_seconds,
                    'simulation_refinement_seconds': t.simulation_refinement_seconds,
                    'trajectory_optimization_seconds': t.trajectory_optimization_seconds,
                    'motion_candidates': t.motion_candidates}
            rows.append(row)
            print(json.dumps({'stack': row['stack'], 'step': row['step'],
                              **{m: [v['status'], round(v['seconds'], 2)]
                                 for m, v in row['modes'].items()}}), flush=True)
    write_json(args.output, {
        'schema': 1, 'platform_name': args.platform,
        'stacks': {s.name: hashlib.sha256(s.read_bytes()).hexdigest() for s in args.stack},
        'source': fingerprint(ROOT), 'native': native_identity(),
        'platform': platform.platform(), 'cpu_count': os.cpu_count(),
        'timing_scope': 'One solve_pick_place per plan and mode with the app configuration; '
                        'GPU mode adds configure_cuda_pick_place. Sampling is not seeded.',
        'plans': rows})


if __name__ == '__main__':
    main()
