"""Regression checks for frozen grasp-seed replay and its exact validation."""
import copy
from pathlib import Path
import tempfile
import unittest

import grasp_workload as workload


class FrozenGraspWorkloadTest(unittest.TestCase):
    def test_replay_reproduces_references_for_any_worker_count(self):
        data = workload.read_json(Path(__file__).parent / 'data/grasp-tabletop.json.gz')
        data['passes'] = [dict(data['passes'][0], seeds=data['passes'][0]['seeds'][:3],
                               reference=data['passes'][0]['reference'][:3])]
        with tempfile.TemporaryDirectory() as directory:
            prepared = workload.prepare(data, Path(directory))
            for workers, profiled in ((1, False), (2, False), (1, True)):
                _, rows = workload.run(prepared, workers, profiled=profiled)
                workload.validate(data, rows)
                if profiled:
                    summary = workload.summarize(data, rows)
                    self.assertEqual(summary['seeds'], 3)
                    self.assertGreater(summary['evaluations'], 3)

    def test_validation_rejects_changes(self):
        expected = {'grasp': {'opening': 0.5}, 'solver': {'iters': 3, 'converged': False}}
        altered = copy.deepcopy(expected)
        altered['solver']['converged'] = True
        with self.assertRaises(AssertionError):
            workload.compare(altered, expected)
        altered = copy.deepcopy(expected)
        altered['grasp']['opening'] = 0.5 + 1e-15
        with self.assertRaises(AssertionError):
            workload.compare(altered, expected)

    def test_unsupported_schema_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'schema'):
            workload.prepare({'schema': 2}, Path('.'))


if __name__ == '__main__':
    unittest.main()
