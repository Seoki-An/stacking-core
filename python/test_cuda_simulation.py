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





class SimulatorReuseTest(unittest.TestCase):
    def test_changing_batches_phases_samples_and_failure_recovery(self):
        """Reusable storage and phase graphs must not leak prior jobs or samples."""
        model = core.BodyModel.dsf(1, np.concatenate([np.eye(3), -np.eye(3)]) * .05,
                                   mass=1., inertia=np.eye(3), sharpness=2)
        scene = core.SceneSnapshot(1, [core.BodyInstance(
            2, model, np.array([0., 0., 10., 0., 0., 0., 1.]))])
        capacity = core.CudaCapacity.small(3)
        simulator = core.CudaSimulator(capacity)

        def problem(identifier, steps, stride, fail=False):
            phase = core.CudaSimulationPhase()
            phase.dt, phase.steps, phase.sample_stride = .002, steps, stride
            phase.motion_limit = 1e-8 if fail else 0.
            continuation = core.CudaSimulationPhase()
            continuation.dt, continuation.steps = .002, 33
            continuation.continue_previous = True
            item = core.CudaSimulationProblem()
            item.request_id, item.scene = identifier, scene
            item.phases = [phase, continuation]
            return item

        def value(result):
            return (result.status, result.snapshot.body_pose(2).tolist(),
                    [(p.status, p.steps, p.quiet_steps, p.max_energy,
                      p.max_motion_integral, dict(p.motion_integrals), p.unconverged_steps)
                     for p in result.phases],
                    [(s.phase, s.step, s.snapshot.body_pose(2).tolist()) for s in result.samples])

        retained = []
        for specs in [[(31, 3, False)],
                      [(65, 1, False), (32, 5, True), (33, 0, False)],
                      [(0, 0, False)], [(97, 2, False), (64, 7, False)],
                      [(33, 0, False)]]:
            problems = [problem(i, *spec) for i, spec in enumerate(specs)]
            expected = core.CudaSimulator(capacity).run(problems)
            actual = simulator.run(problems)
            self.assertEqual([value(r) for r in actual], [value(r) for r in expected])
            for old, saved in retained:
                self.assertEqual(value(old), saved)
            retained.extend((r, value(r)) for r in actual)
        with self.assertRaises(ValueError):
            simulator.run([problems[0], problems[0]])
        self.assertEqual([value(r) for r in simulator.run(problems)],
                         [value(r) for r in core.CudaSimulator(capacity).run(problems)])



class ExternalForceTest(unittest.TestCase):
    def test_force_pulse_stops_inside_one_native_rollout(self):
        model = core.BodyModel.dsf(1, np.concatenate([np.eye(3), -np.eye(3)]) * .05,
                                  mass=2., inertia=np.eye(3))
        scene = core.SceneSnapshot(1, [core.BodyInstance(2, model, np.array([0., 0., 10., 0., 0., 0., 1.]))])
        config = core.SimulationConfig(); config.gravity = np.zeros(3)
        phase = core.CudaSimulationPhase(); phase.dt = .01; phase.steps = 20; phase.sample_stride = 1
        phase.external_forces = {2: np.array([2., 0., 0.])}; phase.external_force_steps = 10
        problem = core.CudaSimulationProblem(); problem.scene = scene; problem.config = config; problem.phases = [phase]
        sim = core.CudaSimulator(core.CudaCapacity.small(1)); out, = sim.run([problem])
        self.assertEqual(out.status.name, 'complete')
        np.testing.assert_allclose(out.snapshot.body_linear_velocity(2), [.1, 0., 0.], atol=1e-6)
        history = out.sample_poses(2)
        np.testing.assert_allclose(history[:, 0], [.0001*sum(min(k, 10) for k in range(1,n+1)) for n in range(1,21)], atol=1e-6)
        np.testing.assert_array_equal(scene.body_pose(2), [0., 0., 10., 0., 0., 0., 1.])
        cpu = core.Simulator(config); ref = scene
        for n in range(20):
            ref = cpu.step(ref, .01, external_forces=phase.external_forces if n < 10 else {}).snapshot
        np.testing.assert_allclose(out.snapshot.body_pose(2), ref.body_pose(2), atol=1e-6)
        for force, steps in [({99: np.ones(3)}, 10), ({2: np.array([np.inf,0.,0.])},10), ({2:np.ones(3)},0)]:
            phase.external_forces = force; phase.external_force_steps = steps; problem.phases = [phase]
            with self.assertRaises(ValueError): sim.run([problem])

if __name__ == '__main__':
    if not core.cuda_capabilities()['devices']:
        sys.exit(77)
    unittest.main()
