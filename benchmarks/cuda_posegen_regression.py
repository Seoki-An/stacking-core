"""Capture exact GPU outputs and warmed timings before/after a scheduling change.

Run each build in its own process using PYTHONPATH. Keep the first capture and
pass it as --reference for subsequent builds. Comparisons cover every exposed
result property, including failures; no numerical tolerances are relaxed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import stacking_core as core
import posegen_workload as workload


def canonical(value):
    # JSON round-trips binary64 exactly and distinguishes signed zero. Explicit
    # nonfinite tokens also compare deterministically in failure diagnostics.
    return json.dumps(value, sort_keys=True, allow_nan=True, separators=(',', ':'))


def capture(repeats):
    report = {
        'source': workload.fingerprint(workload.ROOT),
        'binary': workload.native_identity(),
        'harness_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'sharpness_cap': 24,
        'workloads': {},
    }
    for name in ('tabletop-placed3', 'excavator-recorded22'):
        path = Path(__file__).parent / 'data' / (name + '.json.gz')
        raw = workload.read_json(path)
        for model in raw['models']:
            model['sharpnesses'] = [min(value, 24) for value in model['sharpnesses']]
        rows = [row for stream in workload.prepare(raw) for row in stream]
        items = [core.CudaPosegenBatchItem(i, problem, config)
                 for i, (_, config, problem) in enumerate(rows)]
        solver = core.CudaPoseGenerator(core.CudaCapacity.small(len(items)))
        results = workload.plain(solver.solve(items))  # warmup; upload models
        expected = canonical(results)
        assert len(results) == 256 and 'result' in results[0]
        assert 'solver' in results[0]['result']  # guard against empty serialization
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            current = solver.solve(items)
            samples.append(time.perf_counter() - start)
            if canonical(workload.plain(current)) != expected:
                raise RuntimeError(f'{name}: repeated solve changed its outputs')
        report['workloads'][name] = {
            'input_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'results': results,
            'results_sha256': hashlib.sha256(expected.encode()).hexdigest(),
            'seconds': samples,
            'median_seconds': statistics.median(samples),
            'allocated_bytes': solver.allocated_bytes,
        }
        print(f'{name}: median {statistics.median(samples):.6f} s', flush=True)
        del solver
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    if args.output.exists():
        parser.error('--output already exists; retain previous evidence')
    reference = workload.read_json(args.reference) if args.reference else None
    report = capture(args.repeats)
    failed = False
    if reference:
        report['reference'] = str(args.reference)
        for name, record in report['workloads'].items():
            old = reference['workloads'][name]
            changed = [i for i, (a, b) in enumerate(zip(record['results'], old['results']))
                       if canonical(a) != canonical(b)]
            same = not changed and len(record['results']) == len(old['results'])
            record['exact_match'] = same
            record['changed_rows'] = changed
            record['time_reduction'] = 1 - record['median_seconds'] / old['median_seconds']
            print(f'{name}: exact match={same}; changed rows={changed}', flush=True)
            failed |= not same
    # Diagnostics may contain infinities/NaNs, unlike the workload input format.
    import gzip
    data = (json.dumps(report, indent=2, allow_nan=True) + '\n').encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as stream:
        stream.write(gzip.compress(data, mtime=0) if args.output.suffix == '.gz' else data)
    if failed:
        raise SystemExit('GPU outputs changed; see the saved comparison')


if __name__ == '__main__':
    main()
