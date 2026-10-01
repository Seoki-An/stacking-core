"""Pack the retained consumer scene into CUDA storage; no GPU solve is claimed."""
from pathlib import Path
import unittest
import stacking_core as core
import posegen_workload as workload


class CudaWorkloadPackingTest(unittest.TestCase):
    def test_recorded_scene_batches_and_overflow(self):
        capabilities = core.cuda_capabilities()
        self.assertEqual(capabilities['posegen_solve'], capabilities['compiled'])
        if not capabilities['devices']:
            self.skipTest(capabilities['error'] or 'no CUDA device')
        data = workload.read_json(Path(__file__).parent / 'data/excavator-recorded22.json.gz')
        streams = workload.prepare(data)
        rows = [row for stream in streams for row in stream]
        items = [core.CudaPosegenBatchItem(i, problem, config)
                 for i, (_, config, problem) in enumerate(rows)]
        context = core.CudaContext()
        workspace = context.create_workspace(core.CudaCapacity.small(32))
        for begin in range(0, len(items), 32):
            result = workspace.upload_posegen(items[begin:begin + 32])
            for offset, status in enumerate(result):
                self.assertEqual(status.request_id, begin + offset)
                self.assertEqual(status.status, core.CudaStatus.ready)
                self.assertEqual(status.body_count, 24)
                spec = rows[begin + offset][0]
                self.assertEqual(status.geometry_count, sum(spec['profile']['geometries_per_body']))
        expected_models = {b['model_id'] for spec, _, _ in rows for b in spec['bodies']}
        self.assertEqual(context.model_count, len(expected_models))
        workspace.upload_posegen(items[:32])
        self.assertEqual(context.model_count, len(expected_models))
        small = core.CudaCapacity.small(32)
        small.bodies = 23
        limited = context.create_workspace(small)
        for status in limited.upload_posegen(items[:32]):
            self.assertEqual(status.status, core.CudaStatus.capacity_overflow)
            self.assertEqual(status.resource, core.CudaResource.bodies)
            self.assertEqual(status.required, 24)
            self.assertEqual(status.capacity, 23)
            self.assertEqual(status.body_count, 0)
        self.assertEqual(workspace.upload_posegen([]), [])
        # The workspace, not its Python context wrapper, owns the device lifetime.
        del context
        self.assertEqual(workspace.upload_posegen(items[:1])[0].status, core.CudaStatus.ready)


if __name__ == '__main__':
    unittest.main()
