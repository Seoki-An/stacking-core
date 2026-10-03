"""CUDA constraint and scene rollout bindings."""
import sys
import unittest
import numpy as np
import stacking_core as core


class ConstraintBindingsTest(unittest.TestCase):
    def test_batch_warm_state_and_ownership(self):
        self.assertTrue(core.cuda_capabilities()['simulation_constraints_3d'])
        self.assertTrue(core.cuda_capabilities()['simulation_solve'])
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

    def test_scene_rollout_and_continuation(self):
        nodes = np.concatenate([np.eye(3), -np.eye(3)]) * .5
        model = core.BodyModel.dsf(1, nodes, mass=2., inertia=np.eye(3), sharpness=2)
        scene = core.SceneSnapshot(1, [core.BodyInstance(2, model, np.array([0., 0., 10., 0., 0., 0., 1.]))])
        first = core.CudaSimulationPhase()
        first.dt, first.steps, first.sample_stride = .002, 10, 3
        second = core.CudaSimulationPhase()
        second.dt, second.steps, second.continue_previous = .002, 10, True
        problem = core.CudaSimulationProblem()
        problem.scene, problem.phases = scene, [first, second]
        simulator = core.CudaSimulator(core.CudaCapacity.small(2))
        result, = simulator.run([problem])
        self.assertEqual(result.status, core.CudaSimulationStatus.complete)
        expected = core.Simulator().step_n(scene, .002, 20)
        np.testing.assert_allclose(result.snapshot.body_pose(2), expected.snapshot.body_pose(2), atol=3e-5)
        self.assertEqual(len(result.phases), 2)
        self.assertGreater(result.phases[1].motion_integrals[2], result.phases[0].motion_integrals[2])
        self.assertEqual([s.step for s in result.samples], [3, 6, 9, 10])
        retained = result.snapshot.body_pose(2).copy()
        simulator.run([problem])
        np.testing.assert_array_equal(result.snapshot.body_pose(2), retained)
        np.testing.assert_array_equal(scene.body_pose(2), [0., 0., 10., 0., 0., 0., 1.])

    def test_continuation_can_raise_minimum_time_and_cap_total_steps(self):
        nodes = np.concatenate([np.eye(3), -np.eye(3)]) * .5
        model = core.BodyModel.dsf(1, nodes, mass=2., inertia=np.eye(3), sharpness=2)
        scene = core.SceneSnapshot(1, [core.BodyInstance(2, model, np.array([0., 0., 10., 0., 0., 0., 1.]))])
        first = core.CudaSimulationPhase()
        first.dt, first.steps = .002, 10
        second = core.CudaSimulationPhase()
        second.dt, second.steps, second.continue_previous = .002, 100, True
        second.min_steps, second.max_total_steps = 15, 20
        problem = core.CudaSimulationProblem()
        problem.scene, problem.phases = scene, [first, second]
        simulator = core.CudaSimulator(core.CudaCapacity.small(1))
        result, = simulator.run([problem])
        self.assertEqual([p.steps for p in result.phases], [10, 10])
        expected = core.Simulator().step_n(scene, .002, 20)
        np.testing.assert_allclose(result.snapshot.body_pose(2), expected.snapshot.body_pose(2), atol=3e-5)
        second.max_total_steps = 5
        problem.phases = [first, second]
        capped, = simulator.run([problem])
        self.assertEqual([p.steps for p in capped.phases], [10, 0])



if __name__ == '__main__':
    if not core.cuda_capabilities()['devices']:
        sys.exit(77)
    unittest.main()
