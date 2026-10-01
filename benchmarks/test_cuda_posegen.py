"""Exercise Python results and completed-job isolation on retained geometry."""
from pathlib import Path
import unittest

import numpy as np
import stacking_core as core
import posegen_workload as workload


class CudaPosegenTest(unittest.TestCase):
    def test_capacity_and_queue_reuse(self):
        if not core.cuda_capabilities()['devices']:
            self.skipTest('no CUDA device')
        data = workload.read_json(Path(__file__).parent / 'data/excavator-recorded22.json.gz')
        for model in data['models']:
            model['sharpnesses'] = [min(value, 24) for value in model['sharpnesses']]
        rows = [row for stream in data['streams'] for row in stream]
        # Contact-rich scenes, a rejected geometry trial, and a long-running
        # job exercise queue draining, cached backgrounds, and inactive slots.
        data['streams'] = [[rows[i] for i in (0, 31, 116, 223)]]
        items = [core.CudaPosegenBatchItem(i, problem, cfg)
                 for i, (_, cfg, problem) in enumerate(workload.prepare(data)[0])]
        cap = core.CudaCapacity.small(len(items))
        padded = core.CudaPoseGenerator(cap)
        cap.pairs = 512
        compact = core.CudaPoseGenerator(cap)
        def records(result):
            out = workload.plain(result)
            for slot, record in enumerate(out):
                if record['failed_query'] is not None:
                    self.assertEqual(record['failed_query']['job'], slot)
                    # This diagnostic uses the current batch slot, whereas
                    # comparisons after reordering use stable request IDs.
                    record['failed_query']['job'] = record['request_id']
            return out

        expected = records(padded.solve(items))
        self.assertEqual(expected, records(compact.solve(items)))
        self.assertEqual(expected[::-1], records(compact.solve(items[::-1])))
        self.assertEqual(expected[:1], records(compact.solve(items[:1])))
        self.assertEqual(expected, records(compact.solve(items)))

    def test_completed_job_isolation(self):
        if not core.cuda_capabilities()['devices']:
            self.skipTest('no CUDA device')
        self.assertTrue(core.cuda_capabilities()['posegen_experimental'])
        data = workload.read_json(Path(__file__).parent / 'data/excavator-recorded22.json.gz')
        for model in data['models']:
            model['sharpnesses'] = [min(value, 24) for value in model['sharpnesses']]
        rows = [row for stream in data['streams'] for row in stream]
        # Row 116 exercises geometry-trial rejection on the reference GPU.
        # The comparison remains valid if another architecture resolves it.
        data['streams'] = [[rows[116], rows[223]]]
        prepared = workload.prepare(data)[0]
        items = [core.CudaPosegenBatchItem(i+40, problem, cfg)
                 for i, (_, cfg, problem) in enumerate(prepared)]
        solver = core.CudaPoseGenerator(core.CudaCapacity.small(2))
        single = solver.solve(items[:1])[0]
        mixed = solver.solve(items)[0]
        self.assertEqual(single.request_id, mixed.request_id)
        self.assertEqual(single.status, mixed.status)
        self.assertEqual(single.geometry_rejections, mixed.geometry_rejections)
        self.assertIsNotNone(single.result)
        self.assertIsNotNone(mixed.result)
        self.assertLessEqual(mixed.geometry_rejections, mixed.result.solver.iters)
        self.assertEqual(single.result.solver.iters, mixed.result.solver.iters)
        self.assertEqual(single.result.solver.objective_evals, mixed.result.solver.objective_evals)
        self.assertEqual(single.result.solver.trust_region_radius, mixed.result.solver.trust_region_radius)
        np.testing.assert_array_equal(single.result.optimal_pose, mixed.result.optimal_pose)
        np.testing.assert_array_equal(single.gradient, mixed.gradient)
        np.testing.assert_array_equal(single.hessian, mixed.hessian)
        if single.failed_feature is not None:
            self.assertIsNotNone(single.failed_query)
            self.assertEqual(single.failed_feature.residual, mixed.failed_feature.residual)
        self.assertEqual(solver.solve([]), [])


if __name__ == '__main__':
    unittest.main()
