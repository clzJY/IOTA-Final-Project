"""Compact successful state demonstrations from the official scripted expert."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from .environment import scripted_demonstration


def collect_one(args):
    vendor, seed, output = args
    start = time.monotonic()
    path = Path(output) / f'episode_{seed}.npz'
    if path.exists():
        with np.load(path) as d:
            success = bool(np.max(d['stage']) == 4)
        return dict(seed=seed, success=success, path=str(path), reused=True,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    data = scripted_demonstration(vendor, seed)
    success = bool(np.max(data['stage']) == 4)
    # Retain failed-attempt metadata, but do not populate a successful BC
    # dataset with failures. No image arrays are generated or transferred.
    record = dict(seed=seed, success=success, max_stage=int(np.max(data['stage'])),
                  seconds=time.monotonic()-start)
    if success:
        tmp = path.with_suffix('.partial.npz')
        np.savez_compressed(tmp, **data)
        os.replace(tmp, path)
        record.update(path=str(path), bytes=path.stat().st_size,
                      sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--vendor', required=True); p.add_argument('--output', required=True)
    p.add_argument('--seed-start', type=int, required=True)
    p.add_argument('--attempts', type=int, required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--evidence', required=True)
    a = p.parse_args(); Path(a.output).mkdir(parents=True, exist_ok=True)
    evidence = Path(a.evidence); evidence.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    jobs = [(a.vendor, a.seed_start+i, a.output) for i in range(a.attempts)]
    with concurrent.futures.ProcessPoolExecutor(a.workers) as ex, (evidence/'attempts.jsonl').open('a') as log:
        rows = []
        for row in ex.map(collect_one, jobs):
            rows.append(row); log.write(json.dumps(row)+'\n'); log.flush()
            print(json.dumps(row), flush=True)
    report = dict(attempts=len(rows), successes=sum(r['success'] for r in rows),
                  seconds=time.monotonic()-started, workers=a.workers,
                  state_schema='qpos30/qvel28/current_ctrl16; no images, time, stage or future',
                  action_alignment='state immediately before same joint action; stage after action',
                  rows=rows)
    (evidence/'collection.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
