import gc
from pathlib import Path
import threading
import unittest

import numpy as np

import stacking_core


ASSET_DIR = Path(__file__).resolve().parent / "assets"
if not ASSET_DIR.exists():
    ASSET_DIR = Path(__file__).resolve().parents[1] / "test" / "planner" / "assets"


def identity_pose(z: float = 0.0) -> np.ndarray:
    return np.array([0.0, 0.0, z, 0.0, 0.0, 0.0, 1.0])


class SimulationBindingsTest(unittest.TestCase):
    def test_sceneid_scan_and_gap_screen(self) -> None:
        nodes = np.array(
            [[x, y, z] for x in (-0.4, 0.4)
             for y in (-0.4, 0.4) for z in (-0.4, 0.4)]
        )
        stone = stacking_core.BodyModel.dsf(1, nodes, 1.0, np.eye(3))
        ground = stacking_core.BodyModel.plane(2)
        scene = stacking_core.SceneSnapshot(
            7,
            [
                stacking_core.BodyInstance(
                    0, ground, identity_pose(),
                    mobility=stacking_core.Mobility.STATIC,
                ),
                stacking_core.BodyInstance(1, stone, identity_pose(0.5)),
            ],
        )
        surface = stacking_core.SceneIdSurface(
            np.array([[0.0, 0.0, 0.0]]), identity_pose(0.5)
        )
        problem = stacking_core.SceneIdProblem(
            stacking_core.SceneView(scene, [0, 1]), 7,
            np.array([[0.0, 0.0, 1.0], [9.0, 0.0, 0.0]]),
            0, 1, 1, [stacking_core.SceneIdStone(1, surface)],
        )
        config = stacking_core.SceneIdConfig()
        result = stacking_core.evaluate_sceneid(problem, config)
        self.assertEqual(result.scan.matches[0].entity_id, 1)
        self.assertIsNone(result.scan.matches[1].entity_id)
        self.assertEqual(result.scan.stones[0].inliers, 1)
        self.assertTrue(result.gaps.nonpenetrating)

        poses = np.array([identity_pose(0.2)])
        penetrated = stacking_core.evaluate_sceneid(problem, config, poses)
        self.assertFalse(penetrated.gaps.nonpenetrating)
        self.assertGreater(len(penetrated.gaps.contacts), 0)

        proposal = stacking_core.SceneIdentifier(config).solve(problem)
        self.assertEqual(proposal.status,
                         stacking_core.SceneIdStatus.INSUFFICIENT_OBSERVATION)
        self.assertIsNone(proposal.snapshot)
        self.assertTrue(proposal.gap_screen.nonpenetrating)
        self.assertEqual(proposal.entity_ids, [1])
        self.assertEqual(proposal.icp.status,
                         stacking_core.SceneIdIcpStatus.CONVERGED)
        self.assertEqual(proposal.physical.status,
                         stacking_core.SceneIdPhysicalStatus.CONVERGED)
        self.assertTrue(proposal.physical.gaps.nonpenetrating)
        self.assertTrue(proposal.physical.force_solver.converged)
        self.assertEqual(proposal.proposed_scan.stones[0].inliers, 1)
        np.testing.assert_allclose(proposal.proposed_poses[0], identity_pose(0.5))

        samples = np.array([
            [0.0, 0.0, 0.5], [0.2, 0.0, 0.5],
            [0.0, 0.2, 0.5], [0.2, 0.2, 0.6],
        ])
        visible = stacking_core.SceneIdProblem(
            stacking_core.SceneView(scene, [0, 1]), 7,
            samples + np.array([0.0, 0.0, 0.5]),
            0, 1, 1,
            [stacking_core.SceneIdStone(
                1, stacking_core.SceneIdSurface(samples))],
        )
        config.scan_sigma = 0.1
        config.outlier_cutoff = 0.25
        config.reference_scan_points = 4.0
        accepted = stacking_core.SceneIdentifier(config).solve(visible)
        self.assertEqual(accepted.status, stacking_core.SceneIdStatus.IDENTIFIED)
        self.assertTrue(accepted.consensus.converged)
        self.assertEqual(len(accepted.consensus.multiplier), 1)
        self.assertEqual(accepted.placed_evidence.inliers, 4)
        self.assertFalse(accepted.evidence[0].prior_carried)
        self.assertIsNotNone(accepted.snapshot)
        np.testing.assert_allclose(accepted.snapshot.body_pose(1),
                                   identity_pose(0.5))

    def test_cuda_capabilities_match_available_backends(self):
        info = stacking_core.cuda_capabilities()
        self.assertEqual(info['posegen_solve'], info['compiled'])
        self.assertEqual(info['posegen_experimental'], info['compiled'])
        self.assertEqual(info['sceneid_scan'], info['compiled'])
        self.assertEqual(info['simulation_solve'], info['compiled'])
        self.assertEqual(info['simulation_constraints_3d'], info['compiled'])
        self.assertEqual(info['compiled'], hasattr(stacking_core, 'CudaContext'))
        self.assertEqual(info['batch_preparation'], info['compiled'])
        if not info['compiled']:
            self.assertEqual(info['devices'], [])
            self.assertIsNone(info['error'])

    def test_constraint_scaling_is_separate_from_physical_damping(self) -> None:
        config = stacking_core.SimulationConfig()
        solver = config.solver
        self.assertEqual(solver.constraint_scale_reference, 0.001)
        self.assertFalse(hasattr(solver, "damping"))
        solver.constraint_scale_reference = 0.02
        config.solver = solver
        config.damping = 0.003
        self.assertEqual(config.solver.constraint_scale_reference, 0.02)
        self.assertEqual(config.damping, 0.003)
        stacking_core.Simulator(config)

    def test_damping_config(self) -> None:
        config = stacking_core.SimulationConfig()
        self.assertEqual(config.damping, 0.0)
        config.damping = 0.5
        self.assertEqual(config.damping, 0.5)
        stacking_core.Simulator(config)
        for invalid in (-1.0, float("inf"), float("nan")):
            config.damping = invalid
            with self.assertRaises(ValueError):
                stacking_core.Simulator(config)

    def test_independent_damping_config(self) -> None:
        config = stacking_core.SimulationConfig()
        self.assertIsNone(config.linear_damping)
        self.assertIsNone(config.angular_damping)
        config.linear_damping, config.angular_damping = 0.5, 1.0
        self.assertEqual(config.linear_damping, 0.5)
        self.assertEqual(config.angular_damping, 1.0)
        stacking_core.Simulator(config)
        for name in ("linear_damping", "angular_damping"):
            for value in (-1., float("inf"), float("nan")):
                setattr(config, name, value)
                with self.assertRaises(ValueError):
                    stacking_core.Simulator(config)
            setattr(config, name, None)
        stacking_core.Simulator(config)

    def test_posegen_wrench_matrix_round_trips(self) -> None:
        objective = stacking_core.PosegenObjectiveConfig()
        expected = 2.0 * np.eye(6)

        objective.k_wrench = expected

        self.assertTrue(np.array_equal(objective.k_wrench, expected))
        with self.assertRaisesRegex(ValueError, "k_wrench must have shape"):
            objective.k_wrench = np.eye(3)

    def test_pose_generator_returns_immutable_native_result(self) -> None:
        nodes = np.array(
            [
                [-0.5, -0.5, -0.5],
                [-0.5, -0.5, 0.5],
                [-0.5, 0.5, -0.5],
                [-0.5, 0.5, 0.5],
                [0.5, -0.5, -0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, -0.5],
                [0.5, 0.5, 0.5],
            ]
        )
        cube = stacking_core.BodyModel.dsf(
            1, nodes, mass=1.0, inertia=np.eye(3)
        )
        scene = stacking_core.SceneSnapshot(
            1,
            [stacking_core.BodyInstance(1, cube, identity_pose(1.5))],
        )

        result = stacking_core.PoseGenerator().solve(
            stacking_core.PosegenProblem(scene, candidate=1)
        )

        self.assertEqual(result.optimal_pose.shape, (7,))
        self.assertTrue(np.all(np.isfinite(result.optimal_pose)))
        self.assertTrue(result.solver.converged)
        self.assertIn(1, result.net_wrench)
        self.assertFalse(hasattr(result, "c_feq"))
        self.assertFalse(hasattr(result, "c_feq_robust"))

        problem = stacking_core.PosegenProblem(scene, candidate=1)
        profiled, profile = stacking_core.PoseGenerator().solve_profiled(problem)
        np.testing.assert_array_equal(profiled.optimal_pose, result.optimal_pose)
        self.assertEqual(profile.bodies, 1)
        self.assertEqual(profile.nodes_per_dsf, [8])
        self.assertEqual(len(profile.evaluations), result.solver.objective_evals)
        self.assertEqual(sum(e.accepted for e in profile.evaluations),
                         result.solver.accepted_iters + 1)
        self.assertEqual(problem.candidate, 1)
        self.assertEqual(problem.targets, [])
        self.assertEqual(problem.boundaries, [])
        self.assertEqual(problem.scene.bodies[0].model_id, 1)
        for evaluation in profile.evaluations:
            self.assertEqual(evaluation.body_degrees, [1])
            self.assertEqual(evaluation.incidences, 1)

    def test_pose_uses_scalar_last_quaternion_at_python_boundary(self) -> None:
        plane = stacking_core.BodyModel.plane(1)
        quaternion_xyzw = np.array([0.2, -0.3, 0.4, 0.5])
        quaternion_xyzw /= np.linalg.norm(quaternion_xyzw)
        pose = np.concatenate(([1.0, 2.0, 3.0], quaternion_xyzw))
        scene = stacking_core.SceneSnapshot(
            1,
            [
                stacking_core.BodyInstance(
                    1,
                    plane,
                    pose,
                    mobility=stacking_core.Mobility.STATIC,
                )
            ],
        )

        self.assertTrue(np.allclose(scene.body_pose(1), pose, atol=1e-12))

    def test_scene_step_returns_canonical_snapshot(self) -> None:
        plane = stacking_core.BodyModel.plane(1, friction=0.6)
        cube = stacking_core.BodyModel.dsf(
            2,
            np.array(
                [
                    [-0.5, -0.5, -0.5],
                    [-0.5, -0.5, 0.5],
                    [-0.5, 0.5, -0.5],
                    [-0.5, 0.5, 0.5],
                    [0.5, -0.5, -0.5],
                    [0.5, -0.5, 0.5],
                    [0.5, 0.5, -0.5],
                    [0.5, 0.5, 0.5],
                ]
            ),
            mass=1.0,
            inertia=np.eye(3),
            friction=0.6,
            sharpness=100,
        )
        scene = stacking_core.SceneSnapshot(
            1,
            [
                stacking_core.BodyInstance(
                    1,
                    plane,
                    identity_pose(),
                    mobility=stacking_core.Mobility.STATIC,
                ),
                stacking_core.BodyInstance(2, cube, identity_pose(1.0)),
            ],
        )

        result = stacking_core.Simulator().step(scene, 0.01)

        self.assertEqual(result.snapshot.frame_id, 1)
        self.assertEqual(result.snapshot.body_count, 2)
        self.assertLess(result.snapshot.body_pose(2)[2], 1.0)
        self.assertEqual(result.snapshot.body_pose(2).shape, (7,))
        self.assertTrue(result.solver.converged)

    def test_invalid_pose_shape_is_rejected(self) -> None:
        plane = stacking_core.BodyModel.plane(1)
        with self.assertRaisesRegex(ValueError, "pose must contain"):
            stacking_core.BodyInstance(1, plane, np.zeros(6))

    def test_body_model_accepts_multiple_dsf_components(self) -> None:
        first = np.array(
            [
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
            ]
        )
        second = first + np.array([3.0, 0.0, 0.0])

        model = stacking_core.BodyModel.dsf_components(
            2,
            [first, second],
            mass=1.0,
            inertia=np.eye(3),
            frictions=[0.5, 0.7],
            sharpnesses=[8, 12],
        )

        self.assertEqual(model.geometry_count, 2)
        self.assertEqual(model.mass, 1.0)


class PlannerBindingsTest(unittest.TestCase):
    def make_pick_place_problem(self):
        target_urdf = stacking_core.load_urdf_model(
            str(ASSET_DIR / "stable_pose.urdf")
        )
        target_link = target_urdf.kinematics.find_link("target")
        target_model = target_urdf.body_model(target_link)

        def phase():
            snapshot = stacking_core.SceneSnapshot(
                1,
                [
                    stacking_core.BodyInstance(
                        900,
                        target_model,
                        identity_pose(),
                        mobility=stacking_core.Mobility.KINEMATIC,
                    )
                ],
            )
            return stacking_core.PhaseScene(
                stacking_core.SceneView(snapshot, [900]), 900
            )

        robot_urdf = stacking_core.load_urdf_model(
            str(ASSET_DIR / "excavator_kinematics.urdf")
        )
        model = robot_urdf.kinematics
        tool_link = model.find_link("cs_rotate")
        state = stacking_core.KinematicState(1, model)
        positions = np.array([0.1, 0.2, -0.2, -0.1, 0.1, 0.0])
        state.positions = positions

        robot = stacking_core.MotionRobot(
            state,
            tool_link,
            identity_pose(),
            gripper_opening=-0.2,
        )
        gripper = stacking_core.GripperModel(
            state,
            model.roots[0],
            identity_pose(),
            np.zeros(model.dof_count),
            np.zeros(model.dof_count),
            opening_lower=-0.2,
            opening_upper=0.0,
        )
        grasp = stacking_core.Grasp(state.link_pose(tool_link), opening=-0.1)
        grasp_candidate = stacking_core.GraspCandidate()
        grasp_candidate.grasp = grasp
        grasp_candidate.score = 3.0
        joint_candidate = stacking_core.JointGraspCandidate()
        joint_candidate.grasp = grasp_candidate
        joint_candidate.positions = [positions, positions]
        direct = stacking_core.DirectPlanProblem(
            phase(), phase(), robot, gripper, [joint_candidate]
        )
        return stacking_core.PickPlaceProblem(
            direct,
            phase(),
            np.array([2.0, 3.0, 0.25]),
        )

    @staticmethod
    def direct_only_config():
        config = stacking_core.PickPlaceConfig()
        config.allow_regrasp = False
        config.direct.simulation_refinement = False
        config.direct.approach_distance = 0.0
        config.direct.move_steps = 2
        config.direct.grasp_steps = 2
        config.direct.motion.max_iters = 1
        return config

    def test_scene_view_retains_snapshot(self) -> None:
        model = stacking_core.BodyModel.plane(21)
        snapshot = stacking_core.SceneSnapshot(
            8,
            [stacking_core.BodyInstance(12, model, identity_pose())],
        )
        phase = stacking_core.PhaseScene(
            stacking_core.SceneView(snapshot, [12]), 12
        )

        del snapshot
        gc.collect()

        self.assertEqual(phase.scene.frame_id, 8)
        self.assertEqual(phase.scene.entity_ids, [12])
        self.assertEqual(phase.scene.snapshot.body_count, 1)

    def test_urdf_state_robot_and_gripper_construction(self) -> None:
        urdf = stacking_core.load_urdf_model(
            str(ASSET_DIR / "excavator_kinematics.urdf")
        )
        model = urdf.kinematics
        tool_link = model.find_link("cs_rotate")
        state = stacking_core.KinematicState(3, model)
        state.positions = np.zeros(model.dof_count)
        tool_body = urdf.body_model(tool_link)
        motion_body = stacking_core.MotionLinkBody(tool_link, 101, tool_body)
        grasp_body = stacking_core.GraspLinkBody(tool_link, 201, tool_body)
        contact_geometry = stacking_core.GraspContactGeometry(
            201,
            1,
            stacking_core.GraspContactSide.LEFT,
            stacking_core.GraspContactType.PAD,
        )

        robot = stacking_core.MotionRobot(
            state,
            tool_link,
            identity_pose(),
            collision_bodies=[motion_body],
            self_collision_pairs=[stacking_core.CollisionBodyPair(101, 102)],
        )
        gripper = stacking_core.GripperModel(
            state,
            model.roots[0],
            identity_pose(),
            np.zeros(model.dof_count),
            np.zeros(model.dof_count),
            collision_bodies=[grasp_body],
            contact_geometries=[contact_geometry],
        )

        self.assertEqual(robot.tool_link, tool_link)
        self.assertEqual(robot.collision_bodies[0].entity, 101)
        self.assertEqual(gripper.root_link, model.roots[0])
        self.assertEqual(gripper.contact_geometries[0].entity, 201)
        self.assertEqual(state.link_pose(tool_link).shape, (7,))

    def test_nested_planner_configuration_is_writable(self) -> None:
        config = stacking_core.PickPlaceConfig()

        config.direct.grasp_sampling.max_seeds = 9
        config.direct.grasp_sampling.worker_count = 3
        config.direct.grasp_sampling.max_candidates = 2
        config.direct.grasp_generation.trust_region.max_iters = 17
        config.direct.grasp_generation.force.weight.moment = 8.0
        config.direct.inverse_kinematics.initialization = (
            stacking_core.InverseKinematicsInitialization.PROVIDED
        )
        config.direct.grasp_simulation.pgs_iters = 13
        config.direct.motion.collision_margin = 0.03
        config.direct.worker_count = 4
        config.regrasp.stable_pose.sampling_level = 4
        config.regrasp.worker_count = 2

        self.assertEqual(config.direct.grasp_sampling.max_seeds, 9)
        self.assertEqual(config.direct.grasp_sampling.worker_count, 3)
        self.assertEqual(
            config.direct.grasp_generation.trust_region.max_iters, 17
        )
        self.assertEqual(config.direct.grasp_generation.force.weight.moment, 8.0)
        self.assertEqual(config.direct.grasp_simulation.pgs_iters, 13)
        self.assertEqual(config.direct.worker_count, 4)
        self.assertEqual(config.regrasp.stable_pose.sampling_level, 4)
        self.assertEqual(config.regrasp.worker_count, 2)

    def test_pick_place_success_result_matches_adapter_shape(self) -> None:
        result = stacking_core.solve_pick_place(
            self.make_pick_place_problem(), self.direct_only_config()
        )

        self.assertEqual(result.status, stacking_core.SolveStatus.SUCCESS)
        self.assertEqual(result.selected_index, 0)
        self.assertEqual(len(result.candidates), 1)
        candidate = result.candidates[result.selected_index]
        self.assertEqual(len(candidate.segments), 5)
        self.assertGreater(len(candidate.segments[0].trajectory.samples), 0)
        sample = candidate.segments[0].trajectory.samples[0]
        self.assertEqual(sample.robot.positions.shape, (6,))
        self.assertEqual(sample.frame_from_target.shape, (7,))
        self.assertGreaterEqual(result.timings.total_seconds, 0.0)
        self.assertEqual(result.timings.grasp_candidates, 1)
        self.assertEqual(result.timings.refined_candidates, 1)
        self.assertEqual(result.timings.motion_candidates, 1)

    def test_pick_place_failure_is_structured(self) -> None:
        config = self.direct_only_config()
        config.direct.move_steps = 1

        result = stacking_core.solve_pick_place(
            self.make_pick_place_problem(), config
        )

        self.assertEqual(result.status, stacking_core.SolveStatus.INVALID_PROBLEM)
        self.assertEqual(result.failure.code, "invalid_direct_config")
        self.assertTrue(result.failure.message)
        self.assertFalse(result.failure.retryable)
        self.assertIsNone(result.selected_index)

    def test_pick_place_releases_gil(self) -> None:
        problem = self.make_pick_place_problem()
        config = self.direct_only_config()
        config.direct.move_steps = 300
        started = threading.Event()
        stop = threading.Event()
        counter = [0]

        def worker() -> None:
            started.set()
            while not stop.is_set():
                counter[0] += 1

        thread = threading.Thread(target=worker)
        thread.start()
        started.wait()
        before = counter[0]
        result = stacking_core.solve_pick_place(problem, config)
        after = counter[0]
        stop.set()
        thread.join()

        self.assertEqual(result.status, stacking_core.SolveStatus.SUCCESS)
        self.assertGreater(after, before)



class ExcavatorBindingsTest(unittest.TestCase):
    def test_commissioned_initializer_owns_model_and_refines_seed(self):
        urdf = stacking_core.load_urdf_model(str(ASSET_DIR / "stacking_planner_excavator_kinematics.urdf"))
        model = urdf.kinematics
        state = stacking_core.KinematicState(1, model)
        state.positions = np.array([-.5, .4, -.7, -1., .1, .2])
        # Use the final moving link directly so this regression needs no SciPy.
        end = model.find_link("cs_rotate")
        robot = stacking_core.MotionRobot(state, end, identity_pose())
        names = ["upper_body_joint", "boom_joint", "arm_joint", "bucket_joint", "tilt_joint", "rotate_joint"]
        stacking_core.configure_excavator_ik(robot, names, "cs_rotate", identity_pose())
        target = state.link_pose(end).copy()
        del state, model, urdf
        gc.collect()
        seed = stacking_core.excavator_ik_seed(robot, target)
        self.assertIsNotNone(seed)
        self.assertTrue(np.all(np.isfinite(seed)))
        seeded = robot.initial_state
        seeded.positions = seed
        config = stacking_core.InverseKinematicsConfig()
        config.initialization = stacking_core.InverseKinematicsInitialization.PROVIDED
        config.max_iters = 2000
        result = stacking_core.solve_inverse_kinematics(
            stacking_core.InverseKinematicsProblem(seeded, end, target), config)
        self.assertEqual(result.status, stacking_core.SolveStatus.SUCCESS)
        self.assertLess(result.pos_error ** 2 + result.rot_error, config.tol)
        with self.assertRaisesRegex(ValueError, "six joint names"):
            stacking_core.configure_excavator_ik(robot, names[:5], "cs_rotate", identity_pose())
        with self.assertRaisesRegex(ValueError, "unknown excavator joint"):
            stacking_core.configure_excavator_ik(robot, ["missing", *names[1:]], "cs_rotate", identity_pose())
        target[0] += 100.
        self.assertIsNone(stacking_core.excavator_ik_seed(robot, target))



class ExternalForceTest(unittest.TestCase):
    def test_com_force_and_release_in_free_flight(self):
        c = stacking_core
        model = c.BodyModel.dsf(1, np.concatenate([np.eye(3), -np.eye(3)]) * .05,
                               mass=2., inertia=np.eye(3))
        scene = c.SceneSnapshot(1, [c.BodyInstance(2, model, np.array([0., 0., 10., 0., 0., 0., 1.]))])
        config = c.SimulationConfig(); config.gravity = np.zeros(3)
        sim = c.Simulator(config)
        for n in range(20):
            scene = sim.step(scene, .01, external_forces={2: np.array([2., 0., 0.])} if n < 10 else {}).snapshot
        np.testing.assert_allclose(scene.body_linear_velocity(2), [.1, 0., 0.], atol=1e-10)
        np.testing.assert_allclose(scene.body_pose(2)[:3], [.0155, 0., 10.], atol=1e-10)
        np.testing.assert_allclose(scene.body_angular_velocity(2), 0., atol=1e-10)
        for forces in [{99: np.ones(3)}, {2: np.array([np.nan, 0., 0.])}]:
            with self.assertRaises(ValueError): sim.step(scene, .01, external_forces=forces)

class ScoringBindingsTest(unittest.TestCase):
    def test_kernel_support_rests_on_the_highest_sample(self):
        surface = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, np.nan]])
        offsets = np.array([0, 0], dtype=np.int64), np.array([0, 1], dtype=np.int64)
        support, contact, placement = stacking_core.kernel_support_at_cells(
            surface, *offsets, np.zeros(2), 0.1,
            np.array([1, 0, 2], dtype=np.int64), np.array([0, 0, 1], dtype=np.int64))
        # (1, 0) rests on the 1.0 sample; (0, 0) touches both; (2, 1) meets NaN.
        np.testing.assert_array_equal(support[:2], [0.5, 1.0])
        np.testing.assert_array_equal(contact[:2], [1.0, 0.0])
        np.testing.assert_array_equal(placement[:2], [1.0, 0.0])
        self.assertTrue(np.isnan([support[2], contact[2], placement[2]]).all())

    def test_convex_polygon_distance_is_zero_on_overlap(self):
        square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        distances = stacking_core.convex_polygon_distances(
            square, square, np.array([[2.0, 0.0], [0.5, 0.5], [2.0, 2.0]]))
        np.testing.assert_allclose(distances, [1.0, 0.0, np.sqrt(2.0)])

    def test_convex_union_contains_points_of_any_component(self):
        # Two unit-half-width cubes, centred at x = 0 and x = 3.
        normals = np.vstack((np.eye(3), -np.eye(3)))
        offsets = np.r_[[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [4.0, 1.0, 1.0, -2.0, 1.0, 1.0]]
        points = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [1.5, 0.0, 0.0], [np.nan, 0.0, 0.0]])
        inside = stacking_core.convex_union_contains(
            points, np.vstack((normals, normals)), offsets, np.array([6, 12], dtype=np.int64), 1e-9)
        np.testing.assert_array_equal(inside, [True, True, False, False])

    def test_peak_excursion_adds_weighted_rotation(self):
        initial = identity_pose()
        angle = 0.2
        turned = np.r_[0.1, 0.0, 0.0, 0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)]
        peak = stacking_core.peak_excursion(initial, np.vstack((initial, turned)), 0.5)
        self.assertAlmostEqual(peak, 0.1 + 0.5 * angle)
        self.assertEqual(stacking_core.peak_excursion(initial, np.zeros((1, 7)), 0.5), np.inf)

    def test_score_map_keeps_the_first_of_tied_orientations(self):
        surface = np.zeros((3, 3))
        surface[1, 1] = 1.0
        grid = np.array([-1.0, 0.0, 1.0])
        kernel = (np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64), np.zeros(1))
        wall = (-5.0, -5.0, 5.0, 5.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        def score(normalization=None):
            return stacking_core.score_map(
                grid, grid, surface, [kernel, kernel], 0.1, np.zeros((2, 4)), wall,
                np.zeros((0, 0), dtype=bool), np.zeros(0), np.zeros(0), np.zeros((0, 4)),
                np.zeros((0, 2)), [], 0.0, 1.0, np.zeros((3, 3)),
                (-1.0, 0.0, 0.0, 0.0, 0.0, 0.0), normalization)

        result = score()
        # Lower contact heights score higher; both orientations tie everywhere.
        expected = np.zeros((3, 3))
        expected[1, 1] = -1.0
        np.testing.assert_array_equal(result["scores"], expected)
        np.testing.assert_array_equal(result["orientation_index"], np.zeros((3, 3)))
        self.assertTrue(result["candidate_mask"].all())
        self.assertEqual(len(result["columns"]["score"]), 18)
        self.assertEqual(result["normalization"], (0.0, 1.0, 1, -1.0, 1.0))
        np.testing.assert_array_equal(result["columns"]["normalized_score"][:9],
                                      np.r_[[1.0] * 4, 0.0, [1.0] * 4])
        reference = score((0.0, 2.0, 1, -1.0, 1.0))
        self.assertEqual(reference["scores"][1, 1], -0.5)
        self.assertEqual(reference["normalization"], (0.0, 2.0, 1, -1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
