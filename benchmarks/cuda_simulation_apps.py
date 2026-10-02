"""Full-stack CPU/GPU rollouts of the recorded excavator scene.

All recorded stones are dynamic. Batch slots independently repeat the exact
same initial scene; this is not a replay of MCTS or its acceptance filters.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
import stacking_core as core

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(result, reference, entities):
    errors = {key: [] for key in ["position_m", "orientation_rad", "linear_m_s", "angular_rad_s"]}
    for entity in entities:
        a, b = result.body_pose(entity), reference.body_pose(entity)
        errors["position_m"].append(float(np.linalg.norm(a[:3] - b[:3])))
        dot = abs(a[3:] @ b[3:]) / (np.linalg.norm(a[3:]) * np.linalg.norm(b[3:]))
        errors["orientation_rad"].append(float(2 * np.arccos(np.clip(dot, 0, 1))))
        for key, getter in [("linear_m_s", "body_linear_velocity"), ("angular_rad_s", "body_angular_velocity")]:
            errors[key].append(float(np.linalg.norm(getattr(result, getter)(entity) - getattr(reference, getter)(entity))))
    return errors


def load_scene(apps, fixture):
    for rel in ["packages/stacking-common/src", "apps/excavator/src"]:
        sys.path.insert(0, str(apps / rel))
    from stacking_excavator import ExcavatorApplication
    from stacking_common.planning import SceneObjectInstance, SceneMobility

    app = ExcavatorApplication.from_repository(apps)
    placed = json.loads(fixture.read_text())["placed"]
    ids = [x["object_id"] for x in placed]
    inventory = app.load_inventory(ids, {x["object_id"]: np.array(x["pose"]) for x in placed})
    backend = app.build_core_backend(inventory)
    objects = [SceneObjectInstance(i, x["object_id"], np.array(x["pose"]), SceneMobility.DYNAMIC)
               for i, x in enumerate(placed)]
    scene = backend.scene_builder.build(objects, [backend._ground_body()])
    components = [g for obj in inventory for g in obj.geometries]
    sharpnesses = [g.sharpness for g in components]
    if max(sharpnesses) >= 25:
        raise ValueError("CPU/GPU comparison requires sharpness below 25")
    files = [apps / app.inventory_profile.model_directory / f"model_{i}.obj" for i in ids]
    profile = apps / "apps/excavator/config/solvers/simulation.yml"
    metadata = dict(fixture=str(fixture), fixture_sha256=sha256(fixture),
                    stones=len(placed), bodies=scene.body_count, dsf_components=len(components),
                    nodes_per_component=dict(Counter(len(g.points) for g in components)),
                    sharpnesses=dict(Counter(sharpnesses)),
                    model_sha256={p.name: sha256(p) for p in files}, profile_sha256=sha256(profile),
                    simulation_profile_yaml=profile.read_text(),
                    potential_pairs=sum(a.body_model.geometry_count * b.body_model.geometry_count
                                        for i, a in enumerate(inventory) for b in inventory.objects[i+1:]) + len(components),
                    zero_initial_motion=True, all_stones_dynamic=True)
    return scene, [i+1 for i in range(len(placed))], backend.simulation_config, app.simulation_profile.placement.structural.dt, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apps", type=Path, default=ROOT.parent / "stacking-apps")
    parser.add_argument("--scene", type=Path, default=ROOT / "benchmarks/scenes/excavator-recorded22.json")
    parser.add_argument("--batches", type=int, nargs="+", default=[32, 128, 512])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--dimensions", type=int, nargs="+", choices=[3, 4], default=[3, 4])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.batches) < 1 or args.steps < 1 or args.repeats < 1 or args.warmups < 0:
        parser.error("batch, steps and repeats must be positive; warmups nonnegative")
    if not core.cuda_capabilities()["devices"]:
        raise SystemExit(77)
    scene, entities, config, dt, metadata = load_scene(args.apps.resolve(), args.scene.resolve())
    import stacking_core._native as native
    report = dict(scene=metadata, steps=args.steps, dt=dt, warmups=args.warmups, repeats=args.repeats,
                  core_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                  apps_commit=subprocess.check_output(["git", "-C", str(args.apps), "rev-parse", "HEAD"], text=True).strip(),
                  source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in (ROOT / "src/simulation/cuda").glob("*") if p.is_file()},
                  cpu_workers=12, config="Excavator structural profile; only contact dimension changes between 3D/4D",
                  scope="Independent repetitions of the exact recorded scene; fixed duration, no early stopping or acceptance policy. GPU includes allocations, transfers, full physics and results; CPU uses step_n with warm state cleared before timing. Initial scene/solver creation excluded.",
                  cpu_convergence_scope="Final step only; GPU unconverged_steps covers all timesteps",
                  benchmark_sha256=sha256(Path(__file__)), binary_sha256=sha256(Path(native.__file__)), results=[])
    print(json.dumps(metadata), flush=True)
    for dim in args.dimensions:
        contact = config.contact
        contact.model = core.ContactModel.SINGLE_POINT if dim == 3 else core.ContactModel.LIMIT_SURFACE_4D
        config.contact = contact
        for batch in args.batches:
            phase = core.CudaSimulationPhase()
            phase.dt, phase.steps = dt, args.steps
            problems = []
            for i in range(batch):
                p = core.CudaSimulationProblem()
                p.request_id, p.scene, p.config, p.phases = i, scene, config, [phase]
                problems.append(p)
            capacity = core.CudaCapacity.small(batch)
            gpu = core.CudaSimulator(capacity)
            cpus = [core.Simulator(config) for _ in problems]
            gpu_times, cpu_times = [], []
            with ThreadPoolExecutor(max_workers=12) as workers:
                for repeat in range(args.warmups + args.repeats):
                    start = time.perf_counter()
                    results = gpu.run(problems)
                    gt = time.perf_counter() - start
                    for solver in cpus:
                        solver.clear_warm_start()
                    start = time.perf_counter()
                    refs = list(workers.map(lambda i: cpus[i].step_n(scene, dt, args.steps), range(batch)))
                    ct = time.perf_counter() - start
                    print(f"{dim}D batch={batch} repeat={repeat} GPU={gt:.3f}s CPU12={ct:.3f}s statuses={dict(Counter(str(r.status) for r in results))}", flush=True)
                    if repeat >= args.warmups:
                        gpu_times.append(gt)
                        cpu_times.append(ct)
            errors = {}
            for result, ref in zip(results, refs):
                if result.snapshot is not None:
                    for key, values in compare(result.snapshot, ref.snapshot, entities).items():
                        errors.setdefault(key, []).extend(values)
            row = dict(dimension=dim, batch=batch, gpu_seconds=statistics.median(gpu_times),
                       cpu_12_seconds=statistics.median(cpu_times), gpu_samples=gpu_times, cpu_samples=cpu_times,
                       statuses=dict(Counter(str(r.status) for r in results)),
                       gpu_step_counts=dict(Counter(p.steps for r in results for p in r.phases)),
                       gpu_unconverged_steps=sum(p.unconverged_steps for r in results for p in r.phases),
                       cpu_final_converged=sum(r.solver.converged for r in refs),
                       gpu_final_contacts=dict(Counter(len(r.contacts) for r in results)),
                       cpu_final_contacts=dict(Counter(len(r.contacts) for r in refs)),
                       gpu_final_iters=dict(Counter(p.solver.iters for r in results for p in r.phases)),
                       cpu_final_iters=dict(Counter(r.solver.iters for r in refs)),
                       state_errors={k: dict(max=max(v), median=statistics.median(v)) for k, v in errors.items()},
                       compared_scenes=sum(r.snapshot is not None for r in results),
                       gpu_max_energy=max((p.max_energy for r in results for p in r.phases), default=0),
                       gpu_max_motion_integral=max((p.max_motion_integral for r in results for p in r.phases), default=0))
            row["cpu_max_initial_displacement_m"] = max(
                np.linalg.norm(ref.snapshot.body_pose(e)[:3] - scene.body_pose(e)[:3])
                for ref in refs for e in entities)
            row["gpu_max_initial_displacement_m"] = max(
                (np.linalg.norm(r.snapshot.body_pose(e)[:3] - scene.body_pose(e)[:3])
                 for r in results if r.snapshot is not None for e in entities), default=0.)
            if row["compared_scenes"] == batch and all(r.status == core.CudaSimulationStatus.complete for r in results):
                row["cpu_12_over_gpu"] = row["cpu_12_seconds"] / row["gpu_seconds"]
            report["results"].append(row)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
