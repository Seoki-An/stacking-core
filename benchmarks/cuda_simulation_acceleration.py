"""Time CUDA rollouts and fingerprint states while tuning simulation kernels.

The first call for each model/batch is cold; subsequent calls reuse the simulator.
Fingerprinting is outside the timed region. All batch slots repeat one scene.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import stacking_core as core
from cuda_simulation_apps import ROOT, load_scene, sha256


def state_record(result, entities):
    record = dict(
        status=str(result.status),
        phases=[dict(steps=p.steps, unconverged=p.unconverged_steps,
                     iters=p.solver.iters, primal=p.solver.primal_residual,
                     dual=p.solver.dual_residual) for p in result.phases],
        contacts=len(result.contacts))
    if result.snapshot:
        scene = result.snapshot
        record["state"] = [np.concatenate([
            scene.body_pose(e), scene.body_linear_velocity(e),
            scene.body_angular_velocity(e)]).tolist() for e in entities]
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[32, 512])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=4,
                        help="Total calls per case, including the first cold call")
    args = parser.parse_args()
    if min(args.batches) < 1 or args.steps < 1 or args.repeats < 1:
        parser.error("batches, steps and repeats must be positive")
    scene, entities, config, dt, metadata = load_scene(
        ROOT.parent / "stacking-apps", ROOT / "benchmarks/scenes/excavator-recorded22.json")
    import stacking_core._native as native
    report = dict(scene=metadata, steps=args.steps, dt=dt, repeats=args.repeats,
                  core_commit=subprocess.check_output(
                      ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                  script_sha256=sha256(Path(__file__)),
                  binary_sha256=sha256(Path(native.__file__)),
                  source_sha256={str(p.relative_to(ROOT)): sha256(p)
                                 for folder in ["src/cuda", "src/simulation/cuda"]
                                 for p in (ROOT / folder).glob("*") if p.is_file()},
                  scope=__doc__, results=[])
    models = {3: core.ContactModel.SINGLE_POINT,
              4: core.ContactModel.LIMIT_SURFACE_4D,
              6: core.ContactModel.LIMIT_SURFACE_6D}
    for dim, model in models.items():
        contact = config.contact
        contact.model = model
        config.contact = contact
        for batch in args.batches:
            phase = core.CudaSimulationPhase()
            phase.dt, phase.steps = dt, args.steps
            problems = []
            for i in range(batch):
                problem = core.CudaSimulationProblem()
                problem.request_id, problem.scene = i, scene
                problem.config, problem.phases = config, [phase]
                problems.append(problem)
            simulator = core.CudaSimulator(core.CudaCapacity.small(batch))
            for repeat in range(args.repeats):
                start = time.perf_counter()
                results = simulator.run(problems)
                elapsed = time.perf_counter() - start
                hashes, representative = [], None
                for result in results:
                    record = state_record(result, entities)
                    hashes.append(hashlib.sha256(
                        json.dumps(record, sort_keys=True).encode()).hexdigest())
                    if representative is None:
                        representative = record
                row = dict(dim=dim, batch=batch, repeat=repeat, seconds=elapsed,
                           hashes=sorted(set(hashes)), representative=representative)
                report["results"].append(row)
                print(json.dumps({k: v for k, v in row.items() if k != "representative"}), flush=True)
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                if any(r.status != core.CudaSimulationStatus.complete for r in results):
                    raise RuntimeError("rollout failed; partial report saved")


if __name__ == "__main__":
    main()
