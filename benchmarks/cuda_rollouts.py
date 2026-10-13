"""Resident scene rollouts, including geometry, dynamics, solve and integration.

Run with PYTHONPATH=build-cuda/python. No physical acceptance policy is applied.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import statistics
import time
import numpy as np
import stacking_core as core


def main():
    if not core.cuda_capabilities()["devices"]:
        raise SystemExit(77)
    nodes = np.concatenate([np.eye(3), -np.eye(3)]) * np.array([.4, .6, .5])
    model = core.BodyModel.dsf(1, nodes, mass=2., inertia=np.diag([.3, .4, .5]), sharpness=2)
    ground = core.BodyModel.plane(2, friction=.6)
    records = []
    for dim, contact_model in [(3, core.ContactModel.SINGLE_POINT), (4, core.ContactModel.LIMIT_SURFACE_4D),
                               (6, core.ContactModel.LIMIT_SURFACE_6D)]:
        for batch in [32, 128, 512]:
            config = core.SimulationConfig()
            contact = config.contact
            contact.model = contact_model
            config.contact = contact
            phase = core.CudaSimulationPhase()
            phase.dt, phase.steps = .002, 100
            problems = []
            for i in range(batch):
                bodies = [core.BodyInstance(1, ground, np.array([0., 0., 0., 0., 0., 0., 1.]), mobility=core.Mobility.STATIC)]
                for n in range(2):
                    bodies.append(core.BodyInstance(n+2, model,
                        np.array([0., 0., .49+n*.99+i*1e-5, 0., 0., 0., 1.]),
                        angular=np.array([0., 0., .1]) if dim >= 4 else np.zeros(3)))
                p = core.CudaSimulationProblem()
                p.request_id, p.scene, p.config, p.phases = i, core.SceneSnapshot(1, bodies), config, [phase]
                problems.append(p)
            capacity = core.CudaCapacity.small(batch)
            gpu = core.CudaSimulator(capacity)
            cpus = [core.Simulator(config) for _ in problems]
            gt, ct = [], []
            with ThreadPoolExecutor(max_workers=12) as workers:
                for repeat in range(4):
                    start = time.perf_counter()
                    results = gpu.run(problems)
                    g = time.perf_counter()-start
                    for solver in cpus:
                        solver.clear_warm_start()
                    start = time.perf_counter()
                    refs = list(workers.map(lambda i: cpus[i].step_n(problems[i].scene, phase.dt, phase.steps), range(batch)))
                    c = time.perf_counter()-start
                    if repeat:
                        gt.append(g)
                        ct.append(c)
            errors = dict(position=0., orientation=0., linear_velocity=0., angular_velocity=0.)
            completed = 0
            for result, ref in zip(results, refs):
                if result.snapshot is None:
                    continue
                completed += result.status == core.CudaSimulationStatus.complete
                for entity in [2, 3]:
                    a, b = result.snapshot.body_pose(entity), ref.snapshot.body_pose(entity)
                    errors["position"] = max(errors["position"], float(np.linalg.norm(a[:3]-b[:3])))
                    errors["orientation"] = max(errors["orientation"], float(2*np.arccos(np.clip(abs(a[3:] @ b[3:]), 0, 1))))
                    for key, getter in [("linear_velocity", "body_linear_velocity"), ("angular_velocity", "body_angular_velocity")]:
                        errors[key] = max(errors[key], float(np.linalg.norm(getattr(result.snapshot, getter)(entity)-getattr(ref.snapshot, getter)(entity))))
            row = dict(contact_dimension=dim, batch=batch, steps=phase.steps, dt=phase.dt,
                gpu_seconds=statistics.median(gt), cpu_12_seconds=statistics.median(ct),
                gpu_samples=gt, cpu_samples=ct, completed=completed,
                gpu_unconverged_steps=sum(p.unconverged_steps for r in results for p in r.phases),
                cpu_final_converged=sum(r.solver.converged for r in refs), max_errors=errors)
            records.append(row)
            print(json.dumps(row), flush=True)
    return records


if __name__ == "__main__":
    main()
