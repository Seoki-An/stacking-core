"""Measure repeated SceneID scan evaluations with resident CUDA samples.

Run after a CUDA CMake build with PYTHONPATH=build-cuda/python.
"""

from time import perf_counter

import numpy as np

import stacking_core as core


def main() -> None:
    if not hasattr(core, "SceneIdCudaScan") or not core.cuda_capabilities()["devices"]:
        raise RuntimeError("SceneID CUDA and a GPU are required")
    identity = np.array([0., 0., 0., 0., 0., 0., 1.])
    stone_pose = identity.copy()
    stone_pose[2] = .5
    cube = np.array([[x, y, z] for x in (-.4, .4)
                     for y in (-.4, .4) for z in (-.4, .4)])
    stone = core.BodyModel.dsf(1, cube, 1., np.eye(3))
    ground = core.BodyModel.plane(2)
    scene = core.SceneSnapshot(7, [
        core.BodyInstance(0, ground, identity, mobility=core.Mobility.STATIC),
        core.BodyInstance(1, stone, stone_pose),
    ])
    grid = np.linspace(-.15, .15, 80)
    xx, yy = np.meshgrid(grid, grid)
    samples = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, .5)))
    rng = np.random.default_rng(7)
    observed = samples + np.array([0., 0., .5])
    observed += rng.normal(0., .001, observed.shape)
    observed[::4, 0] += .5  # A fixed outlier crop exercises empty hash cells.
    problem = core.SceneIdProblem(
        core.SceneView(scene, [0, 1]), 7, observed, 0, 1, 1,
        [core.SceneIdStone(1, core.SceneIdSurface(samples))],
    )
    config = core.SceneIdConfig()
    config.outlier_cutoff = .015
    config.reference_scan_points = len(observed)
    resident = core.SceneIdCudaScan(problem, config)
    resident.evaluate()
    started = perf_counter()
    cpu = core.evaluate_sceneid_scan(problem, config)
    cpu_seconds = perf_counter() - started
    started = perf_counter()
    for _ in range(20):
        gpu = resident.evaluate()
    gpu_seconds = (perf_counter() - started) / 20
    if not np.isclose(gpu.loss, cpu.loss, rtol=1e-9, atol=1e-9):
        raise AssertionError((gpu.loss, cpu.loss))
    if [m.entity_id for m in gpu.matches] != [m.entity_id for m in cpu.matches]:
        raise AssertionError("CPU/CUDA assignments differ")
    print(f"points={len(observed)} samples={len(samples)} "
          f"cpu_ms={cpu_seconds * 1000:.2f} "
          f"resident_cuda_ms={gpu_seconds * 1000:.2f} "
          f"speedup={cpu_seconds / gpu_seconds:.2f}x")


if __name__ == "__main__":
    main()
