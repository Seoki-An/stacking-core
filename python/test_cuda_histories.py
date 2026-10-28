"""Selective CUDA histories must preserve full-scene physics and ownership."""
import numpy as np
import pytest
import stacking_core as core

pytestmark = pytest.mark.skipif(
    not core.cuda_capabilities().get('devices'), reason='requires a CUDA device')


def scene():
    model = core.BodyModel.dsf(1, np.concatenate([np.eye(3), -np.eye(3)]) * .1,
                              mass=1., inertia=np.eye(3), sharpness=2)
    return core.SceneSnapshot(1, [core.BodyInstance(
        i, model, np.array([float(i), 0., 3., 0., 0., 0., 1.]),
        linear=np.array([.01*i, 0., 0.]), angular=np.array([0., .02*i, 0.]),
        mobility=core.Mobility.STATIC if i==4 else core.Mobility.DYNAMIC)
        for i in (2,3,4)])


def phase(entities=None, steps=8):
    p=core.CudaSimulationPhase();p.dt=.002;p.steps=steps;p.sample_stride=1
    p.sampled_entities=entities
    return p


def problem(request_id=0, phases=None):
    p=core.CudaSimulationProblem();p.request_id=request_id;p.scene=scene()
    p.phases=[phase()] if phases is None else phases
    return p


def assert_same_physics(actual, expected):
    assert actual.status==expected.status
    assert len(actual.snapshot.bodies)==len(expected.snapshot.bodies)==3
    for body in expected.snapshot.bodies:
        np.testing.assert_array_equal(actual.snapshot.body_pose(body.id),body.pose)
        np.testing.assert_array_equal(actual.snapshot.body_linear_velocity(body.id),body.linear)
        np.testing.assert_array_equal(actual.snapshot.body_angular_velocity(body.id),body.angular)
    assert actual.sample_count==expected.sample_count
    np.testing.assert_array_equal(actual.sample_times,expected.sample_times)
    for a,b in zip(actual.phases,expected.phases):
        assert (a.status,a.steps,a.quiet_steps,a.max_energy,a.max_motion_integral,a.unconverged_steps)==(
            b.status,b.steps,b.quiet_steps,b.max_energy,b.max_motion_integral,b.unconverged_steps)


@pytest.mark.parametrize('entities',[None,[2],[3,2],[4]])
def test_subset_samples_preserve_physics_and_own_their_data(entities):
    sim=core.CudaSimulator(core.CudaCapacity.small(2))
    full,=sim.run([problem()]);p=phase(entities)
    assert p.sampled_entities==entities
    selected,=sim.run([problem(phases=[p])]);assert_same_physics(selected,full)
    ids={2,3,4} if entities is None else set(entities)
    for entity in ids:
        np.testing.assert_array_equal(selected.sample_poses(entity),full.sample_poses(entity))
    for sample in selected.samples:
        assert {b.id for b in sample.snapshot.bodies}==ids
    for missing in {2,3,4}-ids:
        with pytest.raises(IndexError,match='entity ID'):
            selected.sample_poses(missing)
    retained=selected.sample_poses(next(iter(ids))).copy()
    sim.run([problem(phases=[phase([3],17)]),problem(1)])
    np.testing.assert_array_equal(selected.sample_poses(next(iter(ids))),retained)


@pytest.mark.parametrize('entities',[[],[2,2],[99]])
def test_invalid_sample_selection_rejected_before_running(entities):
    sim=core.CudaSimulator(core.CudaCapacity.small(1))
    with pytest.raises(ValueError,match='sampled CUDA entities'):
        sim.run([problem(phases=[phase(entities)])])
    assert sim.run([problem()])[0].status==core.CudaSimulationStatus.complete


def test_mixed_jobs_phases_and_mobility_do_not_leak_history_slots():
    sim=core.CudaSimulator(core.CudaCapacity.small(3))
    second=phase(None,5);second.mobility={2:core.Mobility.STATIC}
    full,=sim.run([problem(phases=[phase(None,6),second])])
    subset=phase([3],5);subset.mobility={2:core.Mobility.STATIC}
    a,b=sim.run([problem(phases=[phase([2,4],6),subset]),problem(1)])
    assert_same_physics(a,full)
    for actual,expected in zip(a.samples,full.samples):
        ids={2,4} if actual.phase==0 else {3}
        assert {v.id for v in actual.snapshot.bodies}==ids
        for entity in ids:
            np.testing.assert_array_equal(actual.snapshot.body_pose(entity),expected.snapshot.body_pose(entity))
    # Entity 2 is deliberately absent from phase 2; never fabricate its history.
    with pytest.raises(IndexError,match='entity ID'):
        a.sample_poses(2)
    assert {v.id for v in b.samples[0].snapshot.bodies}=={2,3,4}
    for count in (1,3,2):
        out=sim.run([problem(i,[phase([2] if i%2 else [3,4])]) for i in range(count)])
        assert len(out)==count


def test_continuation_can_change_history_selection_without_changing_physics():
    sim=core.CudaSimulator(core.CudaCapacity.small(1))
    second=phase(None,5);second.continue_previous=True
    full,=sim.run([problem(phases=[phase(None,6),second])])
    second.sampled_entities=[2]
    compact,=sim.run([problem(phases=[phase([2],6),second])])
    assert_same_physics(compact,full)
    np.testing.assert_array_equal(compact.sample_poses(2),full.sample_poses(2))


def test_no_samples_does_not_change_final_scene():
    sim=core.CudaSimulator(core.CudaCapacity.small(1))
    a=phase([2]);a.sample_stride=0
    full,=sim.run([problem()]);compact,=sim.run([problem(phases=[a])])
    assert compact.sample_count==0
    for body in full.snapshot.bodies:
        np.testing.assert_array_equal(compact.snapshot.body_pose(body.id),body.pose)
