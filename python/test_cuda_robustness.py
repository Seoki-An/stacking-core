"""Native robustness stopping against full-horizon FP64 sample replay."""
import numpy as np
import pytest
import stacking_core as core

pytestmark = pytest.mark.skipif(not core.cuda_capabilities().get('devices'), reason='requires CUDA')


def rotation(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def replay(result, model, phase, rule):
    integral = 0.
    quiet = settled = 0
    for sample in result.samples:
        pose = sample.snapshot.body_pose(2)
        linear = sample.snapshot.body_linear_velocity(2)
        angular = rotation(pose[3:]).T @ sample.snapshot.body_angular_velocity(2)
        energy = (model.mass * float(linear @ linear) + float(angular @ model.inertia @ angular)) / model.mass
        integral += np.sqrt(max(energy, 0.)) * phase.dt
        elapsed = sample.step * phase.dt
        settled = settled + 1 if energy < phase.energy_threshold and elapsed > rule.min_time else 0
        quiet = quiet + 1 if (energy < phase.energy_threshold or integral > .9 * phase.motion_limit) and elapsed > rule.min_time else 0
        if quiet >= phase.quiet_steps or elapsed > rule.max_time or integral > phase.motion_limit:
            status = (core.CudaSimulationStatus.motion_limit if integral > phase.motion_limit else
                      core.CudaSimulationStatus.quiet if quiet >= phase.quiet_steps else
                      core.CudaSimulationStatus.complete)
            return sample, status, quiet, settled, energy, integral
    raise AssertionError('reference did not stop')


@pytest.mark.parametrize('linear,angular,limit,min_time,max_time,quiet_steps', [
    ([0.,0.,0.], [0.,0.,0.], .2, .06, 1., 3),  # Strict minimum time.
    ([.2,0.,0.], [0.,0.,0.], .025, 0., 1., 2),  # Motion limit wins over simultaneous quiet.
    ([.05,0.,0.], [0.,0.,0.], .05, 0., 2., 2),  # Near-limit, not settled.
    ([.02,0.,0.], [0.,0.,0.], 10., 0., .11, 3),  # Strict maximum time.
    ([.1,.02,0.], [.3,-.2,.4], .1, .04, 1., 3),  # Rotated anisotropic inertia.
])
def test_native_stop_matches_full_horizon_replay(linear, angular, limit, min_time, max_time, quiet_steps):
    model = core.BodyModel.dsf(1, np.concatenate([np.eye(3),-np.eye(3)])*.05,
        mass=1.234567890123, inertia=np.array([[.4,.02,.03],[.02,.8,-.01],[.03,-.01,1.2]]), sharpness=2)
    scene = core.SceneSnapshot(1, [core.BodyInstance(2, model,
        np.array([0.,0.,10.,.1,.2,.3,.9]), linear=np.array(linear), angular=np.array(angular))])
    config = core.SimulationConfig()
    config.gravity = np.zeros(3)
    phase = core.CudaSimulationPhase()
    phase.dt, phase.steps, phase.sample_stride = .02, 151, 1
    phase.monitored = [2]
    problem = core.CudaSimulationProblem()
    problem.scene, problem.config, problem.phases = scene, config, [phase]
    simulator = core.CudaSimulator(core.CudaCapacity.small(1))
    reference, = simulator.run([problem])
    rule = core.CudaRobustnessStopping()
    rule.min_time, rule.max_time = min_time, max_time
    phase.energy_threshold, phase.motion_limit, phase.quiet_steps = 1e-9, limit, quiet_steps
    phase.robustness = rule
    expected = replay(reference, model, phase, rule)
    # Native returns just the stopped snapshot and metrics, with no history.
    phase.sample_stride = 0
    problem.phases = [phase]
    actual, = simulator.run([problem])
    sample, status, quiet, settled, energy, integral = expected
    assert actual.status == status
    assert not actual.samples
    stats, = actual.phases
    assert stats.steps == sample.step
    assert stats.quiet_steps == quiet
    assert stats.settled_steps == settled
    assert stats.max_energy == pytest.approx(energy, rel=2e-14, abs=1e-15)
    assert stats.max_motion_integral == pytest.approx(integral, rel=2e-14, abs=1e-15)
    np.testing.assert_array_equal(actual.snapshot.body_pose(2), sample.snapshot.body_pose(2))
    assert stats.steps < phase.steps
    # Sampling is optional and still includes the early final step when enabled.
    phase.sample_stride = 3
    problem.phases = [phase]
    sampled, = simulator.run([problem])
    assert sampled.samples[-1].step == sample.step
    np.testing.assert_array_equal(sampled.samples[-1].snapshot.body_pose(2), sample.snapshot.body_pose(2))


def test_robustness_stopping_rejects_ambiguous_or_invalid_rules():
    model = core.BodyModel.dsf(1, np.concatenate([np.eye(3),-np.eye(3)]), mass=1., inertia=np.eye(3), sharpness=2)
    scene = core.SceneSnapshot(1, [core.BodyInstance(2, model, np.array([0.,0.,10.,0.,0.,0.,1.]))])
    phase = core.CudaSimulationPhase()
    phase.robustness = core.CudaRobustnessStopping()
    phase.quiet_steps = 2
    problem = core.CudaSimulationProblem()
    problem.scene, problem.phases = scene, [phase]
    simulator = core.CudaSimulator(core.CudaCapacity.small(1))
    with pytest.raises(ValueError, match='robustness'):
        simulator.run([problem])  # Explicit single monitored body is mandatory.
    phase.monitored = [2]
    rule = core.CudaRobustnessStopping()
    rule.min_time = float('nan')
    phase.robustness = rule
    problem.phases = [phase]
    with pytest.raises(ValueError, match='robustness'):
        simulator.run([problem])

    phase.robustness = core.CudaRobustnessStopping()
    continued = core.CudaSimulationPhase()
    continued.monitored = [2]
    continued.continue_previous = True
    problem.phases = [phase, continued]
    with pytest.raises(ValueError, match='continued'):
        simulator.run([problem])
