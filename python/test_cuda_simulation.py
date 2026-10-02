"""Frozen 3D SubADMM bindings; full GPU rollouts are intentionally unavailable."""
import sys
import unittest
import numpy as np
import stacking_core as core


class ConstraintBindingsTest(unittest.TestCase):
    def test_batch_warm_state_and_ownership(self):
        self.assertTrue(core.cuda_capabilities()['simulation_constraints_3d'])
        self.assertFalse(core.cuda_capabilities()['simulation_solve'])
        solver = core.CudaConstraintSolver(core.CudaCapacity.small(2))
        node = core.CudaConstraintNode()
        node.momentum = np.array([.1, 0., -.04905, 0., 0., 0.])
        contact = core.CudaConstraintContact()
        contact.jac = [np.eye(3, 6), np.zeros((3, 6))]
        contact.friction = .6
        problem = core.CudaConstraintProblem()
        problem.nodes = [node]
        problem.contacts = [contact]
        config = core.SolverConfig()
        config.constraint_scale_reference = 1.
        config.beta_min = config.beta_max = config.beta_init = 1.
        config.tol_abs = config.tol_rel = 1e-6
        config.stagnation_window = 0
        problem.config = config
        result, = solver.solve([problem])
        self.assertEqual(result.status, core.CudaConstraintStatus.converged)
        np.testing.assert_allclose(result.velocities[0][:3], [.07057, 0., 0.], atol=3e-6)
        retained = result.velocities[0].copy()
        problem.warm_start = result.state
        problem.warm_beta = result.beta
        again, = solver.solve([problem])
        np.testing.assert_allclose(again.velocities[0], retained, atol=3e-6)
        np.testing.assert_array_equal(result.velocities[0], retained)
        self.assertEqual(solver.solve([]), [])
        with self.assertRaises(ValueError):
            solver.solve([problem, problem])


if __name__ == '__main__':
    if not core.cuda_capabilities()['devices']:
        sys.exit(77)
    unittest.main()
