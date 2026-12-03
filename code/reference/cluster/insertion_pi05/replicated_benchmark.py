"""Same-head complete64-rollout benchmark, isolated from scientific updates."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .replicated import serving, ReplicaView
from .estimated import EstimatedNativePool
from .pipelined import PipelinedNativePool
from .per_gpu import PerGpuNativePool
from .horizon import ChunkStatistics, cached_statistics
from iota_rl.state_act.ppo import LengthHead
from iota_rl.visual_state.data import atomic_json, sha256


def main():
    parser = argparse.ArgumentParser()
    for key in ['root', 'operation', 'checkpoint', 'vendor', 'estimator',
                'statistics', 'head', 'output', 'reference_assets',
                'reference_prediction', 'variants']:
        parser.add_argument('--'+key.replace('_', '-'), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    variants = json.loads(args.variants)
    if not variants or any(v['collector'] not in ['baseline', 'pipeline', 'per_gpu'] for v in variants):
        raise ValueError('verified collector candidates')
    vla = serving(args.root, args.checkpoint)
    try:
        packet = np.load(Path(args.reference_assets)/'frozen_input.npz')
        images = {key[4:]: packet[key] for key in packet.files if key.startswith('rgb_')}
        count = 8*getattr(vla, 'copies', 1)
        inputs = ([packet['robot']]*count, [images]*count, [3700000]*count, [0]*count)
        vla.predict(*inputs)
        actual = vla.predict(*inputs)
        reference = np.load(args.reference_prediction)['prediction']
        differences = [float(np.abs(actual[i:i+8]-reference).max()) for i in range(0, count, 8)]
        atomic_json(out/'source_reference.json', dict(
            status='PASS' if max(differences) <= 1e-4 else 'ERROR',
            per_replica_max_abs=differences, fixed_microbatch=8,
            reference=args.reference_prediction))
        if max(differences) > 1e-4:
            raise ValueError('original same-hardware frozen prediction gate')
        statistics = cached_statistics(args.statistics, vla.protocol['dataset_sha256'])
        proxy = ChunkStatistics(statistics['state'], statistics['action'], 'cuda')
        head = LengthHead(proxy).cuda()
        parent = torch.load(args.head, map_location='cpu', weights_only=False)
        head.load_state_dict(parent['head'])
        head.eval()
        rows = []
        for variant in variants:
            n = variant['workers']
            count = len(set(vla.devices))*variant['replicas_per_gpu']
            view = ReplicaView(vla, count)
            if variant['collector'] == 'per_gpu':
                os.environ['IOTA_PIPELINE_WIDTH'] = '8'
                pool = PerGpuNativePool(args.vendor, n, args.estimator, batch_estimation=True)
            elif variant['collector'] == 'pipeline':
                os.environ['IOTA_PIPELINE_WIDTH'] = str(variant['width'])
                pool = PipelinedNativePool(args.vendor, n, args.estimator, batch_estimation=True)
            else:
                pool = EstimatedNativePool(args.vendor, n, args.estimator,
                    batch_estimation=True, overlap_inference=variant['overlap'])
            atomic_json(out/'stage.json', dict(status='WARMING', variant=variant))
            try:
                _, cold = pool.collect(view, list(range(6400000, 6400064)),
                    'ppo', head, proxy, torch.Generator(device='cuda').manual_seed(654321))
                timings = []
                for repeat in range(2):
                    episodes, timing = pool.collect(view, list(range(6401000, 6401064)),
                        'ppo', head, proxy, torch.Generator(device='cuda').manual_seed(654321))
                    for episode in episodes:
                        transitions = episode['transitions']
                        if (not transitions[-1]['done'] or
                            sum(t['k'] for t in transitions) != episode['controls'] or
                            episode['controls'] > 400 or
                            any(not 1 <= t['k'] <= t['h'] <= 50 for t in transitions) or
                            any(t['state'].shape != (74,) or not np.isfinite(t['state']).all() for t in transitions)):
                            raise ValueError('native complete64/causal state/actual-k contract')
                    if len(episodes) != 64 or {e['seed'] for e in episodes} != set(range(6401000, 6401064)):
                        raise ValueError('native global64 conditions')
                    timing.update(total_controls=sum(e['controls'] for e in episodes),
                        real_decisions=sum(len(e['transitions']) for e in episodes))
                    timings.append(timing)
                    atomic_json(out/'stage.json', dict(status='MEASURED',
                        variant=variant, repeat=repeat, timing=timing))
                row = dict(variant=variant, cold=cold, repeats=timings,
                    median_seconds=float(np.median([t['seconds'] for t in timings])))
                rows.append(row)
                atomic_json(out/'throughput.json', dict(rows=rows, head=args.head,
                    head_sha256=sha256(args.head), role='ENGINEERING_ONLY'))
            finally:
                pool.close()
        baseline = rows[0]['median_seconds']
        def rate(row, key):
            return sum(t[key] for t in row['repeats'])/sum(t['seconds'] for t in row['repeats'])
        eligible = [r for r in rows if rate(r, 'real_decisions') >= .98*rate(rows[0], 'real_decisions') and rate(r, 'total_controls') >= .98*rate(rows[0], 'total_controls')]
        if not eligible: raise ValueError('no valid work-normalized baseline')
        best = min(eligible, key=lambda row: row['median_seconds'])
        selected = best if best['median_seconds'] <= .95*baseline else rows[0]
        atomic_json(out/'COMPLETE.json', dict(status='PASS',
            role='ENGINEERING_ONLY_SAME_HEAD_GLOBAL64', head=args.head,
            head_sha256=sha256(args.head), base_sha256=vla.checkpoint_sha256,
            rows=rows, baseline_seconds=baseline, selected_variant=selected['variant'],
            selected_workers=selected['variant']['workers'],
            selected_round64_seconds=selected['median_seconds'],
            measured_speedup=baseline/selected['median_seconds'],
            physical_devices=sorted(set(vla.devices)),
            allocated_logical_devices=vla.devices,
            physical_model_mapping_recorded=True,
            meaningful_gain_threshold=.95, final200=False))
    finally:
        vla.close()


if __name__ == '__main__':
    main()
