"""Bulk samples preserve snapshot values and outlive reusable CUDA storage."""
import numpy as np
import pytest
import stacking_core as core

pytestmark = pytest.mark.skipif(not core.cuda_capabilities().get('devices'), reason='requires CUDA')


@pytest.mark.parametrize('stride', [0, 1, 3])
@pytest.mark.parametrize('continuation', [False, True])
def test_bulk_samples_match_snapshots_and_own_data(stride, continuation):
    model = core.BodyModel.dsf(1, np.concatenate([np.eye(3), -np.eye(3)]) * .05,
                              mass=1.25, inertia=np.diag([.1, .2, .3]), sharpness=2)
    scene = core.SceneSnapshot(1, [core.BodyInstance(
        i, model, np.array([i, .2, 10., .1, .2, .3, .9]),
        linear=np.array([.1, .2, -.3]), angular=np.array([.3, -.2, .1])) for i in (2, 3)])
    phases = []
    for steps in (35, 17):
        p = core.CudaSimulationPhase()
        p.dt, p.steps, p.sample_stride = .002, steps, stride
        p.continue_previous = continuation and bool(phases)
        phases.append(p)
    problem = core.CudaSimulationProblem()
    problem.scene, problem.phases = scene, phases
    simulator = core.CudaSimulator(core.CudaCapacity.small(1))
    result, = simulator.run([problem])
    assert result.sample_count == len(result.samples)
    np.testing.assert_array_equal(result.sample_times, [s.time for s in result.samples])
    expected = {}
    for entity in (2, 3):
        expected[entity] = np.array([s.snapshot.body_pose(entity) for s in result.samples]).reshape(-1, 7)
        np.testing.assert_array_equal(result.sample_poses(entity), expected[entity])
    samples = result.samples
    saved_motion = [(s.snapshot.body_linear_velocity(2), s.snapshot.body_angular_velocity(2)) for s in samples]
    simulator.run([problem])
    del simulator, problem, scene, model, result
    for index, sample in enumerate(samples):
        for entity in (2, 3):
            np.testing.assert_array_equal(sample.snapshot.body_pose(entity), expected[entity][index])
        np.testing.assert_array_equal(sample.snapshot.body_linear_velocity(2), saved_motion[index][0])
        np.testing.assert_array_equal(sample.snapshot.body_angular_velocity(2), saved_motion[index][1])


def test_bulk_arrays_are_independent_of_result_storage():
    model = core.BodyModel.dsf(1, np.concatenate([np.eye(3), -np.eye(3)]) * .05,
                              mass=1., inertia=np.eye(3), sharpness=2)
    scene = core.SceneSnapshot(1, [core.BodyInstance(2, model, np.array([0., 0., 10., 0., 0., 0., 1.]))])
    phase = core.CudaSimulationPhase()
    phase.steps, phase.sample_stride = 2, 1
    problem = core.CudaSimulationProblem()
    problem.scene, problem.phases = scene, [phase]
    result, = core.CudaSimulator(core.CudaCapacity.small(1)).run([problem])
    expected = result.samples[0].snapshot.body_pose(2)
    bulk = result.sample_poses(2)
    bulk[0, 0] = 123.
    np.testing.assert_array_equal(result.sample_poses(2)[0], expected)
    with pytest.raises(IndexError):
        result.sample_poses(999)
