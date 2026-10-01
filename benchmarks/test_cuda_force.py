"""Freeze CPU contact graphs from retained scenes, then compare GPU graph ADMM."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import stacking_core as core
import posegen_workload as workload

REFERENCE = sys.argv.pop(1) if len(sys.argv) > 1 else None


def export_scenes(data, path):
    with path.open('w') as output:
        def row(*values):
            output.write(' '.join(map(str, values)) + '\n')
        row(len(data['models']))
        for model in data['models']:
            row(model['id'], model['mass'], len(model['nodes']))
            for values in model['inertia']:
                row(*values)
            for nodes, sharpness, friction in zip(model['nodes'], model['sharpnesses'], model['frictions']):
                row(len(nodes), min(sharpness, 24), model['epsilon'], friction)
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


class CudaForceTest(unittest.TestCase):
    def test_python_api(self):
        if not core.cuda_capabilities()['devices']:
            self.skipTest('no CUDA device')
        self.assertTrue(core.cuda_capabilities()['force_graph_solve'])
        self.assertFalse(core.cuda_capabilities()['posegen_solve'])
        solver = core.CudaForceSolver(core.CudaCapacity.small(2))
        p = core.CudaForceProblem()
        p.nodes = [core.CudaForceNode()]
        p.candidate, p.request_id = 0, 123
        e = core.CudaForceContact()
        e.jac = [np.hstack((np.eye(3), np.zeros((3, 3)))), np.zeros((3, 6))]
        p.contacts = [e]
        result = solver.solve([p])[0]
        self.assertEqual(result.job.request_id, 123)
        self.assertEqual(result.status, core.CudaForceStatus.converged)
        force = result.state[0].force[0]
        # For this centered ground contact the cone is inactive: (1+rho) fz=g.
        np.testing.assert_allclose(force, [0, 0, 9.81/1.01], atol=2e-4)
        p.warm_start = result.state
        warm = solver.solve([p])[0]
        self.assertLess(warm.solver.iters, result.solver.iters)
        self.assertEqual(solver.solve([]), [])
        p.contacts = [e, e]
        with self.assertRaises(ValueError):
            solver.solve([p])  # stale warm-start size

    def test_workloads(self):
        if not core.cuda_capabilities()['devices']:
            self.skipTest('no CUDA device')
        self.assertTrue(REFERENCE)
        for name in ('tabletop-placed3', 'excavator-recorded22'):
            with self.subTest(workload=name), tempfile.TemporaryDirectory() as directory:
                data = workload.read_json(Path(__file__).parent / f'data/{name}.json.gz')
                path = Path(directory) / 'force.txt'
                export_scenes(data, path)
                subprocess.run([REFERENCE, str(path)], check=True)


if __name__ == '__main__':
    unittest.main()
