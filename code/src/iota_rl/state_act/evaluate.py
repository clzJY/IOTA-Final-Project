"""Paired reset-condition evaluations of one pinned state ACT checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from .model import restore
from .rollout import Pool


def summary(episodes):
    return dict(completed=len(episodes), success=sum(e['success'] for e in episodes),
        rows=[dict(seed=e['seed'], success=e['success'], controls=e['controls'],
                   max_stage=e['max_stage'], decisions=len(e['transitions']),
                   requested_h=[t['h'] for t in e['transitions']],
                   actual_k=[t['k'] for t in e['transitions']]) for e in episodes])


def main():
    p = argparse.ArgumentParser(); p.add_argument('--checkpoint', required=True)
    p.add_argument('--vendor', required=True); p.add_argument('--output', required=True)
    p.add_argument('--count', type=int, default=24); p.add_argument('--seed-start', type=int, default=300000)
    p.add_argument('--workers', type=int, default=8); p.add_argument('--modes', default='1,4,8,16,25,32,uniform')
    p.add_argument('--device', default='cuda'); a = p.parse_args()
    torch.set_num_threads(2); torch.manual_seed(11)
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    base, _ = restore(a.checkpoint, a.device)
    for parameter in base.parameters(): parameter.requires_grad_(False)
    report = dict(checkpoint_sha256=hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),
                  task='ACT MuJoCo insertion; state-only', final_test=False, methods={})
    pool = Pool(a.vendor, a.workers)
    try:
        for mode in a.modes.split(','):
            generator = torch.Generator(device=a.device).manual_seed(1127)
            episodes, timing = pool.collect(base, list(range(a.seed_start, a.seed_start+a.count)),
                                            mode, generator=generator)
            report['methods'][mode] = {**summary(episodes), 'timing':timing}
            tmp = out/'summary.partial.json'; tmp.write_text(json.dumps(report, indent=2)); tmp.replace(out/'summary.json')
            print(json.dumps(dict(mode=mode, success=sum(e['success'] for e in episodes),
                                  count=len(episodes), timing=timing)), flush=True)
    finally: pool.close()
    report['capability_gate'] = 'PASS' if max(x['success'] for k,x in report['methods'].items() if k!='uniform')>=4 else 'FAIL'
    (out/'COMPLETE.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__': main()
