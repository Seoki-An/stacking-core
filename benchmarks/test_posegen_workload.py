"""Regression checks for faithful frozen worker replay and accounting."""
import copy
from pathlib import Path
import unittest

import posegen_workload as workload


class FrozenWorkloadTest(unittest.TestCase):
    def test_continuation_replay_preserves_worker_history(self):
        data = workload.read_json(Path(__file__).parent / 'data/tabletop-placed3.json.gz')
        # These rotated compound-body proposals exercise the distinction between
        # the original constructor pose and a renormalized canonical quaternion.
        data['streams'] = [data['streams'][i][:4] for i in (2, 3)]
        streams = workload.prepare(data)
        for workers, profiled in ((1, False), (2, False), (1, True)):
            _, _, rows = workload.run(streams, 1, workers, profiled=profiled)
            self.assertEqual(len(rows), 8)
            if profiled:
                summary = workload.summarize_profiles(rows)
                self.assertGreater(summary['distributions']['pair_contacts']['max'], 0)
                self.assertEqual(summary['scene_reuses'], 6)

    def test_result_validation_rejects_changes(self):
        expected = {'pose': [0., 1.], 'solver': {'iters': 3, 'converged': False}}
        altered = copy.deepcopy(expected)
        altered['solver']['converged'] = True
        with self.assertRaises(AssertionError):
            workload.compare(altered, expected)
        altered = copy.deepcopy(expected)
        altered['pose'][0] = 0.01
        with self.assertRaises(AssertionError):
            workload.compare(altered, expected)

    def test_unsupported_schema_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'schema'):
            workload.prepare({'schema': 2})


if __name__ == '__main__':
    unittest.main()
