"""Untimed CPU/GPU trajectory check on the recorded 22-stone scene.

Run after throughput measurements, with PYTHONPATH=build-cuda/python.
"""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np
import stacking_core as core
from cuda_simulation_apps import ROOT, compare, load_scene, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[1, 10, 100, 400])
    args = parser.parse_args()
    if args.checkpoints != sorted(set(args.checkpoints)) or args.checkpoints[0] < 1:
        parser.error("checkpoints must be strictly increasing positive steps")
    scene, entities, config, dt, metadata = load_scene(
        ROOT.parent / "stacking-apps", ROOT / "benchmarks/scenes/excavator-recorded22.json")
    checkpoints = args.checkpoints
    report = dict(checkpoints=checkpoints, dt=dt, scene=metadata,
                  script_sha256=sha256(Path(__file__)),
                  scope="Untimed single-scene diagnostic; CPU all-step convergence counted. "
                        "GPU continued phases preserve warm state.", results=[])
    for dim in [3, 4]:
        contact = config.contact
        contact.model = core.ContactModel.SINGLE_POINT if dim == 3 else core.ContactModel.LIMIT_SURFACE_4D
        config.contact = contact
        problem = core.CudaSimulationProblem()
        problem.scene, problem.config = scene, config
        phases, last = [], 0
        for step in checkpoints:
            phase = core.CudaSimulationPhase()
            phase.dt, phase.steps = dt, step - last
            phase.continue_previous = bool(last)
            phase.sample_stride = 1 if step == checkpoints[-1] else phase.steps
            phases.append(phase)
            last = step
        problem.phases = phases
        result = core.CudaSimulator(core.CudaCapacity.small(1)).run([problem])[0]
        progress = [dict(status=str(p.status), steps=p.steps,
                         unconverged_steps=p.unconverged_steps) for p in result.phases]
        completed = sum(p.steps for p in result.phases)
        last_sample = result.samples[-1] if result.samples else None
        failure = dict(dimension=dim, completed_steps=completed,
                       failure_step=completed + 1 if result.snapshot is None else None,
                       status=str(result.status), phases=progress)
        if last_sample:
            failure["last_successful_poses"] = {
                str(e): last_sample.snapshot.body_pose(e).tolist() for e in entities}
        report.setdefault("rollout_status", []).append(failure)
        print(json.dumps({k: v for k, v in failure.items() if k != "last_successful_poses"}), flush=True)
        cpu, state, unconverged = core.Simulator(config), scene, 0
        for step in range(1, checkpoints[-1] + 1):
            ref = cpu.step(state, dt)
            state = ref.snapshot
            unconverged += not ref.solver.converged
            if step not in checkpoints:
                continue
            index = checkpoints.index(step)
            sample = next((s for s in result.samples
                           if s.phase == index and s.step == phases[index].steps), None)
            row = dict(dimension=dim, step=step, cpu_unconverged_steps=unconverged,
                       cpu_contacts=len(ref.contacts), cpu_iters=ref.solver.iters,
                       gpu_final_status=str(result.status),
                       gpu_unconverged_steps=sum(p.unconverged_steps for p in result.phases[:index+1]),
                       cpu_displacement=max(float(np.linalg.norm(state.body_pose(e)[:3] - scene.body_pose(e)[:3])) for e in entities))
            if sample:
                row["gpu_poses"] = {str(e): sample.snapshot.body_pose(e).tolist() for e in entities}
                row["errors"] = {k: dict(max=max(v), median=statistics.median(v))
                                 for k, v in compare(sample.snapshot, state, entities).items()}
                row["gpu_displacement"] = max(float(np.linalg.norm(sample.snapshot.body_pose(e)[:3] - scene.body_pose(e)[:3])) for e in entities)
                row["gpu_motion_integral"] = result.phases[index].max_motion_integral
            report["results"].append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "gpu_poses"}), flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
