"""Replay retained geometry on GPU; compare native CPU contacts independently."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import stacking_core as core
import posegen_workload as workload

REFERENCE = sys.argv.pop(1) if len(sys.argv) > 1 else None


def export_reference(data, path):
    """Lossless text input for the C++ reference test, without a JSON dependency."""
    with path.open('w') as output:
        def row(*values):
            output.write(' '.join(map(str, values)) + '\n')
        row(len(data['models']))
        for model in data['models']:
            row(model['id'], len(model['nodes']))
            for nodes, sharpness in zip(model['nodes'], model['sharpnesses']):
                row(len(nodes), sharpness, model['epsilon'])
                for node in nodes:
                    row(*node)
        scenes = [stream[0] for stream in data['streams'] if stream]
        row(len(scenes))
        for scene in scenes:
            bodies = [body for body in scene['bodies'] if body['id'] not in scene['targets']]
            row(len(bodies))
            for body in bodies:
                row(body['model_id'], body['id'], *body['pose'])


class CudaGeometryTest(unittest.TestCase):
    def test_retained_workloads(self):
        capabilities = core.cuda_capabilities()
        if not capabilities['devices']:
            self.skipTest(capabilities['error'] or 'no CUDA device')
        self.assertTrue(capabilities['geometry_queries'])
        self.assertEqual(capabilities['geometry_precision'], 'float32')
        self.assertEqual(capabilities['posegen_solve'], capabilities['compiled'])
        for name in ('tabletop-placed3', 'excavator-recorded22'):
            with self.subTest(workload=name):
                data = workload.read_json(Path(__file__).parent / f'data/{name}.json.gz')
                # Initial CPU/GPU parity scope: sharpness < 25. Change the
                # in-memory test copy only; the frozen corpus is left intact.
                for model in data['models']:
                    model['sharpnesses'] = [min(value, 24) for value in model['sharpnesses']]
                if REFERENCE:
                    with tempfile.TemporaryDirectory() as directory:
                        path = Path(directory) / 'geometry.txt'
                        export_reference(data, path)
                        subprocess.run([REFERENCE, str(path)], check=True)
                rows = [stream[0] for stream in workload.prepare(data) if stream]
                context = core.CudaContext()
                capacity = core.CudaCapacity.small(32)
                workspace = context.create_workspace(capacity)
                items = [core.CudaPosegenBatchItem(i, problem, config)
                         for i, (_, config, problem) in enumerate(rows)]
                self.assertTrue(all(s.status == core.CudaStatus.ready
                                    for s in workspace.upload_posegen(items)))
                snapshot = workspace.download()
                pairs = workspace.detect_pairs(.1, excluded_tags=2, candidate_tag=1)
                queries = []
                for job, (_, config, _) in enumerate(rows):
                    self.assertEqual(pairs.jobs[job].status, core.CudaStatus.ready)
                    for pair in pairs.pairs[job]:
                        a = snapshot.geometries[job * capacity.geometries + pair.first]
                        b = snapshot.geometries[job * capacity.geometries + pair.second]
                        body = snapshot.bodies[job * capacity.bodies + b.body]
                        self.assertTrue(body.tags & 1)
                        q = core.CudaQuery()
                        q.job, q.kind = job, core.CudaQueryKind.contact
                        q.first, q.second = a.body, b.body
                        q.geometry_first, q.geometry_second = a.geometry, b.geometry
                        queries.append(q)
                    q = core.CudaQuery()
                    q.job, q.kind = job, core.CudaQueryKind.body_support
                    q.direction = np.array([.3, -.7, 1.2])
                    np.testing.assert_allclose(q.direction, [.3, -.7, 1.2], rtol=1e-7)
                    queries.append(q)
                results = workspace.evaluate(queries)
                self.assertEqual(len(results), len(queries))
                self.assertTrue(results)
                for result in results:
                    self.assertIn(result.status, (core.CudaQueryStatus.success, core.CudaQueryStatus.ill_conditioned))
                    if result.status == core.CudaQueryStatus.ill_conditioned:
                        self.assertLessEqual(abs(result.gap), 32 * np.finfo(np.float32).eps * max(
                            np.linalg.norm(result.point_first), np.linalg.norm(result.point_second)))
                    self.assertEqual(result.d_point_first.shape, (3, 12))
                    self.assertEqual(result.d_point_first.dtype, np.float32)
                    self.assertEqual(result.ds_dx.shape, (3, 3))
                    for field in ('gap', 'point_first', 'normal', 'd_gap', 'd_normal'):
                        self.assertTrue(np.all(np.isfinite(getattr(result, field))))
                allocated = workspace.allocated_bytes
                self.assertEqual(len(workspace.evaluate(queries[:1])), 1)
                self.assertEqual(workspace.allocated_bytes, allocated)
                self.assertEqual(workspace.evaluate([]), [])
                workspace.upload_posegen([])
                self.assertEqual(workspace.evaluate(queries[:1])[0].status,
                                 core.CudaQueryStatus.inactive_job)


if __name__ == '__main__':
    unittest.main()
