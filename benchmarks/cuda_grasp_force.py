"""Step 4 go/no-go: batched GPU cone_admm force solves for grasp lanes.

Every refined candidate of a frozen grasp_workload pass is a lane. Its
force-bearing contacts at the final grasp form one force-closure problem (five
disturbance wrenches), solved cold, then warm after a small perturbation like
one trust-region step. The CPU cost of the existing Newton refinement comes
from a grasp_workload replay report whose profile ran with all workers busy:
force seconds per evaluation, divided by that worker count.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import stacking_core as core

from posegen_workload import distribution, read_json, write_json


def problems_for(record, candidates):
    phase = record['phases'][0]
    center = np.asarray(next(b for b in phase['bodies'] if b['id'] == phase['target_id'])['pose'][:3])
    out = []
    for candidate in candidates:
        if candidate is None:
            continue
        contacts = [core.CudaGraspForceContact(np.asarray(c['feature']['point_second']),
                                               np.asarray(c['feature']['normal']),
                                               float(c['feature']['gap']))
                    for c in candidate['contacts'] if c['force'] is not None]
        if contacts:
            out.append(core.CudaGraspForceProblem(center, contacts))
    return out


def perturbed(problems, results, random):
    """Move every contact like a small trust-region step, warm-started."""
    out = []
    for problem, result in zip(problems, results):
        contacts = []
        for c in problem.contacts:
            axis = random.normal(size=3)
            normal = np.asarray(c.normal) + np.deg2rad(0.5) * np.cross(axis / np.linalg.norm(axis), c.normal)
            contacts.append(core.CudaGraspForceContact(
                np.asarray(c.point) + 1e-3 * random.normal(size=3),
                normal / np.linalg.norm(normal), c.gap + 5e-4 * random.normal()))
        out.append(core.CudaGraspForceProblem(problem.center, contacts, result.state))
    return out


def timed(solver, problems, config, repeats):
    results = solver.solve(problems, config)
    seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        results = solver.solve(problems, config)
        seconds.append(time.perf_counter() - start)
    return results, float(np.median(seconds))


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
    workers = max(m['workers'] for m in report['baseline'])
    cpu_per_eval = profile['seconds']['force_seconds'] / profile['evaluations'] / workers

    config = core.GraspForceConfig()
    force = data['generation']['force']
    config.solver = core.GraspForceSolver.CONE_ADMM
    config.friction = force['friction']
    config.wrench_scale = force['wrench_scale']
    for name, value in force['weight'].items():
        setattr(config.weight, name, value)
    solver = core.CudaGraspForceSolver()
    random = np.random.default_rng(0)
    rows = []
    for index, spec in enumerate(data['passes']):
        problems = problems_for(data['records'][spec['record']], spec['reference'])
        if not problems:
            continue
        cold, cold_seconds = timed(solver, problems, config, args.repeats)
        warm_problems = perturbed(problems, cold, random)
        warm, warm_seconds = timed(solver, warm_problems, config, args.repeats)
        cpu = len(problems) * cpu_per_eval
        rows.append({'pass': index, 'lanes': len(problems),
                     'contacts': distribution([len(p.contacts) for p in problems]),
                     'cold_seconds': cold_seconds, 'warm_seconds': warm_seconds,
                     'cold_iters': distribution([r.iters for r in cold]),
                     'warm_iters': distribution([r.iters for r in warm]),
                     'unconverged': sum(not r.converged for r in cold + warm),
                     'cpu_round_seconds': cpu, 'cold_speedup': cpu / cold_seconds,
                     'warm_speedup': cpu / warm_seconds})
        print(json.dumps({k: rows[-1][k] for k in ('pass', 'lanes', 'cold_seconds', 'warm_seconds',
                                                   'cpu_round_seconds', 'unconverged')}))
    result = {'workload': args.input.name, 'report': args.report.name,
              'cpu_force_seconds_per_evaluation': cpu_per_eval, 'cpu_workers': workers,
              'cold_speedup': distribution([r['cold_speedup'] for r in rows]),
              'warm_speedup': distribution([r['warm_speedup'] for r in rows]),
              'cold_iters_p50': distribution([r['cold_iters']['p50'] for r in rows]),
              'warm_iters_p50': distribution([r['warm_iters']['p50'] for r in rows]),
              'rounds': rows}
    write_json(args.output, result)
    print(json.dumps({k: result[k] for k in ('cpu_force_seconds_per_evaluation', 'cold_speedup',
                                             'warm_speedup', 'cold_iters_p50', 'warm_iters_p50')}))


if __name__ == '__main__':
    main()
