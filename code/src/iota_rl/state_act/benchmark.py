"""Measure mature complete-rollout throughput for a small shared state policy."""
import argparse
import json
from pathlib import Path
import time
import torch
from .model import restore
from .rollout import Pool


def main():
    p = argparse.ArgumentParser(); p.add_argument('--checkpoint', required=True)
    p.add_argument('--vendor', required=True); p.add_argument('--output', required=True)
    a = p.parse_args(); torch.set_num_threads(2)
    base, _ = restore(a.checkpoint, 'cuda'); rows = []
    for count in [4,8,16]:
        tick = time.monotonic(); pool = Pool(a.vendor, count)
        try:
            _, prime = pool.collect(base, list(range(320000,320000+count)), '16')
            startup = time.monotonic()-tick
            episodes, measured = pool.collect(base, list(range(310000,310016)), '16')
            rows.append(dict(simulators=count, policy_copies=1, startup_seconds=startup,
                valid_complete_per_hour=len(episodes)/measured['seconds']*3600,
                timing=measured, successes=sum(e['success'] for e in episodes),
                scope='topology diagnostic repeated conditions, excluded from scientific counts'))
            print(json.dumps(rows[-1]), flush=True)
        finally: pool.close()
    winner = max(rows, key=lambda r:r['valid_complete_per_hour'])
    Path(a.output).write_text(json.dumps(dict(rows=rows, selected_simulators=winner['simulators']),indent=2))


if __name__ == '__main__': main()
