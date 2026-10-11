"""Regression checks for frozen motion-call replay and its exact validation."""
import copy
from pathlib import Path
import tempfile
import unittest

import motion_workload as workload


def cheapest(data, count):
    """The corpus restricted to its fastest free and grasped calls that
    optimize a path."""
    calls = []
    for mode in ('free', 'grasped'):
        same = [c for c in data['calls']
                if c['mode'] == mode and c['captured_profile']['evaluations'] > 0]
        calls += sorted(same, key=lambda c: c['captured_profile']['seconds'])[:count]
    return dict(data, calls=calls)


class FrozenMotionWorkloadTest(unittest.TestCase):
    def test_replay_reproduces_references_for_any_worker_count(self):
        data = cheapest(workload.read_json(
            Path(__file__).parent / 'data/motion-tabletop.json.gz'), 2)
        with tempfile.TemporaryDirectory() as directory:
            prepared = workload.prepare(data, Path(directory))
            for workers in (1, 2):
                _, results = workload.run(data, prepared, workers)
                for index, (result, _) in enumerate(results):
                    workload.check(data, index, result)
            summary = workload.summarize(data, results)
            self.assertEqual(summary['calls'], 4)
            self.assertGreater(summary['evaluations'], 4)

    def test_validation_rejects_changes(self):
        data = cheapest(workload.read_json(
            Path(__file__).parent / 'data/motion-tabletop.json.gz'), 1)
        with tempfile.TemporaryDirectory() as directory:
            prepared = workload.prepare(data, Path(directory))
            result, _ = workload.solve(*prepared[0])
        altered = copy.deepcopy(data)
        reference = altered['calls'][0]['reference']
        reference['trajectory']['samples'][-1]['robot']['positions'][0] += 1e-15
        with self.assertRaises(AssertionError):
            workload.check(altered, 0, result)

    @unittest.skipUnless(hasattr(workload.core, 'CudaMotionSolver'), 'needs the CUDA module')
    def test_gpu_replay_solves_every_call(self):
        data = cheapest(workload.read_json(
            Path(__file__).parent / 'data/motion-tabletop.json.gz'), 2)
        if not workload.core.cuda_capabilities().get('devices'):
            self.skipTest('no CUDA device')
        with tempfile.TemporaryDirectory() as directory:
            prepared = workload.prepare(data, Path(directory))
            _, results, totals = workload.run_gpu(
                data, prepared, workload.core.CudaMotionSolver())
        self.assertTrue(all(result is not None for result in results))
        self.assertGreater(totals['batches'], 0)

    def test_unsupported_schema_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'schema'):
            workload.prepare({'schema': 2}, Path('.'))


if __name__ == '__main__':
    unittest.main()
