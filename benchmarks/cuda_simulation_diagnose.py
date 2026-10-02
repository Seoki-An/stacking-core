"""Capture exact simulation query failures and compare isolated CPU/GPU geometry.

This is a diagnostic: it does not change simulation or collision tolerances.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import stacking_core as core
from cuda_simulation_apps import ROOT, load_scene, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", type=Path,
                        default=ROOT / "build-cuda/test/cuda/stacking-core-cuda-contact-diagnosis")
    args = parser.parse_args()
    apps = ROOT.parent / "stacking-apps"
    scene_file = ROOT / "benchmarks/scenes/excavator-recorded22.json"
    scene, entities, config, dt, metadata = load_scene(apps, scene_file)
    from stacking_excavator import ExcavatorApplication
    import stacking_core._native as native
    app = ExcavatorApplication.from_repository(apps)
    placed = json.loads(scene_file.read_text())["placed"]
    inventory = app.load_inventory([x["object_id"] for x in placed],
                                   {x["object_id"]: np.array(x["pose"]) for x in placed})
    report = dict(scene=metadata, dt=dt, requested_steps=400,
                  binary_sha256=sha256(Path(native.__file__)),
                  script_sha256=sha256(Path(__file__)), replay_sha256=sha256(args.replay),
                  source_sha256={str(p.relative_to(ROOT)): sha256(p)
                                 for p in (ROOT / "src/simulation/cuda").glob("*") if p.is_file()},
                  query_status_codes={0: "success", 5: "ill_conditioned"},
                  termination_codes={0: "converged", 1: "iteration_limit", 2: "stalled"},
                  results=[])
    for dim in [3, 4]:
        contact = config.contact
        contact.model = core.ContactModel.SINGLE_POINT if dim == 3 else core.ContactModel.LIMIT_SURFACE_4D
        config.contact = contact
        problem = core.CudaSimulationProblem()
        problem.scene, problem.config = scene, config
        phase = core.CudaSimulationPhase()
        phase.dt, phase.steps = dt, 400
        problem.phases = [phase]
        result, = core.CudaSimulator(core.CudaCapacity.small(1)).run([problem])
        failure = result.geometry_failure
        if failure is None:
            row = dict(dimension=dim, status=str(result.status),
                       completed_steps=sum(p.steps for p in result.phases),
                       snapshot_available=result.snapshot is not None,
                       geometry_failure=None)
            report["results"].append(row)
            print(json.dumps(row), flush=True)
            continue
        query = failure.query
        first, ga, second, gb = failure.pair
        row = dict(dimension=dim, phase=failure.phase, step=failure.step,
                   pair=list(failure.pair),
                   object_components=[[inventory[e-1].object_id, g] for e, g in [(first, ga), (second, gb)]],
                   direction_query=failure.direction_query, status=str(query.status),
                   termination=str(query.termination), iters=query.iters, residual=query.residual,
                   linear_residual=query.linear_residual, gap=query.gap,
                   normal=query.normal.tolist(), point_first=query.point_first.tolist(),
                   point_second=query.point_second.tolist(),
                   pose_first=list(failure.pose_first), pose_second=list(failure.pose_second),
                   snapshot_poses={str(e): failure.snapshot.body_pose(e).tolist() for e in entities})
        lines = []
        for entity, geometry_index in [(first, ga), (second, gb)]:
            geometry = inventory[entity-1].geometries[geometry_index-1]
            lines.append(f"{len(geometry.points)} {int(geometry.sharpness)} {np.finfo(float).eps}")
            lines.append(" ".join(map(str, failure.snapshot.body_pose(entity))))
            lines.extend(" ".join(map(str, node)) for node in geometry.points)
        canonical = "\n".join(lines) + "\n"
        exact = canonical + " ".join(map(str, list(failure.pose_first) + list(failure.pose_second))) + "\n"
        row["pair_fixture"] = exact
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pair.txt"
            for label, fixture in [("exact_device_pose_replay", exact),
                                   ("normalized_snapshot_replay", canonical)]:
                path.write_text(fixture)
                output = subprocess.check_output([str(args.replay), str(path)], text=True)
                row[label] = [json.loads(line) for line in output.splitlines()]
        # Exact replay must match the actual rejected device query.
        replay = row["exact_device_pose_replay"][1]
        assert replay["iters"] == query.iters and replay["residual"] == query.residual
        assert replay["gap"] == query.gap
        report["results"].append(row)
        print(json.dumps({k: row[k] for k in ["dimension", "step", "object_components", "termination", "residual", "gap"]}), flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
