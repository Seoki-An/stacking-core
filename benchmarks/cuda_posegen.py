"""Report experimental FP32 posegen agreement on frozen native stage inputs.

This is a diagnostic benchmark, not a parity assertion or a consumer rollout.
Assets remain unchanged; sharpness is capped at 24 in the in-memory copy.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import stacking_core as core
import posegen_workload as workload


def export_evaluations(data, path):
    with path.open('w') as output:
        def row(*values):
            output.write(' '.join(map(str, values)) + '\n')
        row(len(data['models']))
        for model in data['models']:
            row(model['id'], model['mass'], len(model['nodes']))
            for values in model['inertia']:
                row(*values)
            for nodes, sharpness, friction in zip(model['nodes'], model['sharpnesses'], model['frictions']):
                row(len(nodes), sharpness, model['epsilon'], friction)
                for node in nodes:
                    row(*node)
        scenes = [scene for stream in data['streams'] for scene in stream]
        row(len(scenes))
        for scene in scenes:
            row(len(scene['bodies']), scene['candidate'], len(scene['targets']), len(scene['boundaries']))
            row(*scene['targets'])
            row(*scene['boundaries'])
            for body in scene['bodies']:
                row(body['model_id'], body['id'], *body['pose'])
            obj, solver = scene['config']['objective'], scene['config']['force_solver']
            row(*(obj[name] for name in ('rho', 'eps_comp', 'eps_cone', 'k_comp', 'gravity',
                 'ground_height', 'narrow_phase_scene_tol', 'narrow_phase_candidate_tol')))
            for values in obj['k_wrench']:
                row(*values)
            row(*(solver[name] for name in ('max_iters', 'beta_contact', 'beta_consensus',
                                            'beta_update_interval', 'tol_abs', 'tol_rel')))
            row(*(obj[name] for name in ('eps_gap', 'eps_target', 'k_gap', 'k_gap_c', 'k_target',
                 'k_potential', 'k_xy', 'k_box', 'k_reg', 'k_lower', 'w_box')))
            hausdorff = scene['config']['hausdorff']
            row(*(hausdorff[name] for name in ('max_iters', 'radius_init', 'gain_ratio_lower_thresh',
                 'gain_ratio_upper_thresh', 'radius_reduction_rate', 'radius_expansion_rate')))


def distribution(values):
    if not values:
        return None
    return dict(zip(('median', 'p95', 'max'), map(float, np.quantile(values, [.5, .95, 1]))))


def run(name, reference):
    path = Path(__file__).parent / f'data/{name}.json.gz'
    data = workload.read_json(path)
    for model in data['models']:
        model['sharpnesses'] = [min(value, 24) for value in model['sharpnesses']]
    with tempfile.TemporaryDirectory() as directory:
        export = Path(directory) / 'scenes.txt'
        export_evaluations(data, export)
        initial = json.loads(subprocess.check_output([str(reference), str(export)], text=True))['evaluations']
    rows = [row for stream in workload.prepare(data) for row in stream]
    items = [core.CudaPosegenBatchItem(i, problem, cfg) for i, (_, cfg, problem) in enumerate(rows)]
    solver = core.CudaPoseGenerator(core.CudaCapacity.small(len(items)))
    start = time.perf_counter()
    results = solver.solve(items)
    gpu_seconds = time.perf_counter() - start
    start = time.perf_counter()
    cpu = [core.PoseGenerator(cfg).solve(problem) for _, cfg, problem in rows]
    cpu_seconds = time.perf_counter() - start
    comparisons = []
    for i, (g, c) in enumerate(zip(results, cpu)):
        row = {'index': i, 'status': str(g.status).split('.')[-1],
               'geometry_rejections': g.geometry_rejections,
               'cpu_converged': c.solver.converged, 'cpu_force_converged': c.solver.force_solver.converged}
        if g.failed_feature is not None:
            f = g.failed_feature
            row['failed_geometry'] = {'status': str(f.status), 'termination': str(f.termination),
                                      'residual': f.residual, 'gap': f.gap}
        if g.result is not None:
            r = g.result
            q1, q2 = r.optimal_pose[3:], c.optimal_pose[3:]
            cosine = abs(float(np.dot(q1, q2) / (np.linalg.norm(q1) * np.linalg.norm(q2))))
            row.update(position_error=float(np.linalg.norm(r.optimal_pose[:3] - c.optimal_pose[:3])),
                       angle_error=2*float(np.arccos(np.clip(cosine, 0, 1))),
                       residual_error=max((float(np.linalg.norm(np.asarray(r.net_wrench[k])-w)) /
                                           (1+float(np.linalg.norm(w))) for k,w in c.net_wrench.items()), default=0.),
                       gap_error=abs(r.c_gap-c.c_gap), gpu_iters=r.solver.iters, cpu_iters=c.solver.iters,
                       gpu_force_converged=r.solver.force_solver.converged)
        comparisons.append(row)
    initial_failures = [r for r in initial if r['status'] != 0 or r['gpu_contacts'] != r['cpu_contacts'] or
                        r.get('value_error', float('inf')) > 5e-4 or r.get('gradient_error', float('inf')) > 2e-3 or
                        r.get('hessian_error', float('inf')) > 3e-3 or r.get('residual_error', float('inf')) > 5e-4]
    return {'fixture_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'jobs': len(rows),
            'allocated_bytes_after_solve': solver.allocated_bytes,
            'timing': {'gpu_first_upload_solve_download_seconds': gpu_seconds,
                       'serial_cpu_cold_solve_seconds': cpu_seconds},
            'initial_evaluation': {'matching': len(initial)-len(initial_failures),
                                   'mismatches_or_unresolved': initial_failures},
            'status_counts': dict(Counter(r['status'] for r in comparisons)),
            'position_error': distribution([r['position_error'] for r in comparisons if 'position_error' in r]),
            'angle_error': distribution([r['angle_error'] for r in comparisons if 'angle_error' in r]),
            'full_solves': comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = {'experimental': True, 'precision': 'float32', 'sharpness_cap': 24,
              'scope': 'Independent frozen inputs from all four continuation stages; fresh CPU solver per input. No CPU retries. Not propagated continuation chains or apps acceptance.',
              'capabilities': core.cuda_capabilities(), 'workloads': {}}
    root = Path(__file__).resolve().parents[1]
    sources = sorted([*root.glob('src/posegen/cuda/*'), *root.glob('src/cuda/*'),
                      root / 'test/cuda/posegen_test.cpp', Path(__file__).resolve()])
    report['source_sha256'] = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in sources if path.is_file()}
    report['reference_binary_sha256'] = hashlib.sha256(args.reference.read_bytes()).hexdigest()
    for name in ('tabletop-placed3', 'excavator-recorded22'):
        report['workloads'][name] = run(name, args.reference.resolve())
        print(name, report['workloads'][name]['status_counts'], flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
