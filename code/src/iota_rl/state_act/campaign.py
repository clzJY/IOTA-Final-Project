"""Portable standalone course adapter of the archived campaign_v16.

Same model, losses, optimizer, warmup and actual-k PPO. Uses the documented
stage1 plus continuation reset streams; raw traces are losslessly compressed,
checkpoints every10rounds, and development at200/500/1000/2000.
This reproduces the scientific recipe, not cross-runtime bitwise trajectories.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from .model import restore
from .ppo import LengthHead, update
from .rollout import Pool
from .evaluate import summary
from .schedule import training_conditions
from .trace import pack_rollouts


def write_json(path, data):
    tmp = path.with_suffix('.partial.json'); tmp.write_text(json.dumps(data, indent=2)); os.replace(tmp, path)


def snapshot(path, head, ao, co, generator, iteration, lineage):
    payload = dict(head=head.state_dict(), actor_optimizer=ao.state_dict(),
                   critic_optimizer=co.state_dict(), generator=generator.get_state(),
                   torch_rng=torch.get_rng_state(), iteration=iteration, lineage=lineage)
    tmp = path.with_suffix('.partial.pt'); torch.save(payload, tmp); os.replace(tmp, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore_head(path, head, ao, co, generator):
    cp = torch.load(path, map_location=next(head.parameters()).device, weights_only=False)
    head.load_state_dict(cp['head'], strict=True); ao.load_state_dict(cp['actor_optimizer'])
    co.load_state_dict(cp['critic_optimizer']); generator.set_state(cp['generator'].cpu())
    torch.set_rng_state(cp['torch_rng'].cpu()); return cp


def main():
    p = argparse.ArgumentParser(); p.add_argument('--checkpoint', required=True)
    p.add_argument('--vendor', required=True); p.add_argument('--output', required=True)
    p.add_argument('--evidence', required=True)
    p.add_argument('--workers', type=int, default=16); p.add_argument('--seed', type=int, default=11)
    p.add_argument('--iterations', type=int, default=200); p.add_argument('--episodes', type=int, default=64)
    p.add_argument('--finite-only', action='store_true'); p.add_argument('--resume')
    p.add_argument('--observation-label', default='current qpos/qvel/ctrl; actor also sees full predicted chunk')
    p.add_argument('--estimator-sha256')
    p.add_argument('--device', default='cuda'); a = p.parse_args()
    torch.set_num_threads(2); torch.manual_seed(a.seed); np.random.seed(a.seed)
    base, _ = restore(a.checkpoint, a.device)
    for param in base.parameters(): param.requires_grad_(False)
    base_before = {k:v.clone() for k,v in base.state_dict().items()}
    head = LengthHead(base).to(a.device)
    ao = torch.optim.Adam(head.actor.parameters(), lr=1e-4)
    co = torch.optim.Adam(head.critic.parameters(), lr=1e-3)
    generator = torch.Generator(device=a.device).manual_seed(a.seed+100)
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    evidence = Path(a.evidence); evidence.mkdir(parents=True, exist_ok=True)
    lineage = dict(observation=a.observation_label,estimator_sha256=a.estimator_sha256,base_sha256=hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),
        algorithm='categorical SMDP-PPO', gamma=.9947, lam=.99, clip=.05, epochs=5,
        actor_lr=1e-4, critic_lr=1e-3, minibatch=2048, state_dimension=74,
        horizon=32, sparse_binary_only=True, frozen_base=True, seed=a.seed,
        length_train_seed_range="stage1:400000/420000/440000;after200:1000000/1200000/1400000", episodes_per_iteration=a.episodes,
        iterations=a.iterations, no_final200=True)
    write_json(evidence/'lineage.json', lineage)
    pool = Pool(a.vendor, a.workers); start = time.monotonic(); start_iteration = 0
    def evaluate_checkpoint(completed):
        destination = out/f'development_{completed:04d}.json'
        report = json.loads(destination.read_text()) if destination.exists() else dict(
            base_sha256=lineage['base_sha256'], seed=a.seed, methods={}, final200=False)
        evaluation = Pool(a.vendor,16)
        try:
            for mode in ['1','4','8','16','25','32','uniform','ppo']:
                if mode in report['methods']: continue
                gen=torch.Generator(device=a.device).manual_seed(65536+a.seed)
                episodes,timing=evaluation.collect(base,list(range(500000,500100)),mode,
                    head if mode=='ppo' else None,gen)
                report['methods'][mode]={**summary(episodes),'timing':timing}
                write_json(destination,report)
        finally: evaluation.close()
    try:
        if a.resume:
            cp = restore_head(a.resume, head, ao, co, generator)
            assert cp['lineage'] == lineage
            start_iteration = cp['iteration']+1
        else:
            warm_seeds = list(range(480000+a.seed*128,480000+a.seed*128+(16 if a.finite_only else 128)))
            warm, timing = pool.collect(base, warm_seeds, 'uniform', head, generator)
            if sum(e['success'] for e in warm) == 0:
                raise RuntimeError('no sparse-success signal in uniform warmup; inspect base first')
            metrics = update(head, base, ao, co, warm, generator, epochs=20, critic_only=True)
            if metrics['value_std'] < 1e-4: raise RuntimeError('constant value critic after warmup')
            write_json(evidence/'warmup.json', dict(metrics=metrics, timing=timing, episodes=summary(warm)))
            # Real finite rollout+PPO and next-update optimizer/RNG restoration.
            finite, timing = pool.collect(base, list(range(470000+a.seed*32,470000+a.seed*32+16)),
                                          'ppo', head, generator)
            before_path = out/'finite_before.pt'
            snapshot(before_path, head, ao, co, generator, -1, lineage)
            expected = update(head, base, ao, co, finite, generator)
            reference = {k:v.clone() for k,v in head.state_dict().items()}
            restore_head(before_path, head, ao, co, generator)
            actual = update(head, base, ao, co, finite, generator)
            diff = max(float((v-reference[k]).abs().max()) for k,v in head.state_dict().items())
            if diff > 1e-6: raise RuntimeError(f'PPO optimizer restore mismatch {diff}')
            if not all(torch.equal(v, base_before[k]) for k,v in base.state_dict().items()):
                raise RuntimeError('frozen ACT parameters changed')
            if any(p.grad is not None for p in base.parameters()): raise RuntimeError('gradient entered ACT')
            write_json(evidence/'finite_gate.json', dict(status='PASS', next_update_parameter_max_abs=diff,
                metrics=actual, timing=timing, success=sum(e['success'] for e in finite),
                frozen_generator_exact=True))
            snapshot(out/'finite_after.pt', head, ao, co, generator, -1, lineage)
            if a.finite_only: return
            # Engineering updates are never promoted as the formal initial
            # actor. Start a fresh uniform head, fresh optimizers and warmup.
            torch.manual_seed(a.seed); head = LengthHead(base).to(a.device)
            ao = torch.optim.Adam(head.actor.parameters(), lr=1e-4)
            co = torch.optim.Adam(head.critic.parameters(), lr=1e-3)
            generator.manual_seed(a.seed+100)
            warm, timing = pool.collect(base, warm_seeds, 'uniform', head, generator)
            update(head, base, ao, co, warm, generator, epochs=20, critic_only=True)
            snapshot(out/'initial_uniform_warm.pt', head, ao, co, generator, -1, lineage)
        if a.resume and start_iteration in [200,500,1000,2000]: evaluate_checkpoint(start_iteration)
        with (evidence/'metrics.jsonl').open('a') as log:
            for iteration in range(start_iteration, a.iterations):
                if time.monotonic()-start > 12*3600:
                    raise RuntimeError('12 hour campaign ceiling reached; preserve last checkpoint')
                # Disjoint reset streams across training seeds; neither
                # development500000 nor final700000 conditions are accessed.
                seeds = training_conditions(a.seed, iteration, a.episodes)
                episodes, timing = pool.collect(base, seeds, 'ppo', head, generator)
                update_rng = generator.get_state()
                result = update(head, base, ao, co, episodes, generator)
                row = dict(iteration=iteration, metrics=result, timing=timing,
                           total_seconds=time.monotonic()-start)
                if result['value_std'] < 1e-5: raise RuntimeError('critic became constant')
                log.write(json.dumps(row)+'\n'); log.flush(); print(json.dumps(row), flush=True)
                # Compact complete episodes preserve behavior distributions,
                # actual-k rewards and model-version lineage for later audits.
                pack_rollouts(evidence/f'rollout_{iteration:04d}.npz', episodes, update_rng)
                if (iteration+1)%10==0 or iteration+1==a.iterations:
                    sha = snapshot(out/f'head_{iteration:04d}.pt', head, ao, co, generator, iteration, lineage)
                    write_json(out/'latest.json', dict(iteration=iteration, sha256=sha,
                                                     checkpoint=str(out/f'head_{iteration:04d}.pt')))
                if iteration+1 in [200,500,1000,2000]:
                    evaluate_checkpoint(iteration+1)
        if a.iterations not in [200,500,1000,2000]: evaluate_checkpoint(a.iterations)
        write_json(out/'COMPLETE.json', dict(iterations=a.iterations, development100=True,
                                             seconds=time.monotonic()-start, final200=False))
    finally: pool.close()


if __name__ == '__main__': main()
