"""Versioned continuation of the completed 200-round state ACT length PPO.

The old base and reward recipe remain frozen. New reset streams are separate
from old training, all development conditions, and the locked test set.
"""
from __future__ import annotations
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import time
import uuid
import numpy as np
import torch
from .model import restore
from .ppo import LengthHead, update
from .rollout import Pool
from .campaign import snapshot, restore_head
from .evaluate import summary

BASE_SHA = '128813595051d42f260de1378cd55891c45956af251197fffefeb21960739e36'
PARENTS = {11:'dcd8d19bbb375c7a930618e1c47c415910724c32dc5e3ac3afdf7f6b00f0b3d6',
           23:'fc58d070ff139f8cddc838d221f41e87bc87723a43a0d8b91e6c7f366d68e71a',
           37:'2fc66949362a479ded628047cb25de2790ce00f2253aaf7eb947fac9d31b093a'}
STREAMS = {11:1000000, 23:1200000, 37:1400000}
MILESTONES = (500, 1000, 2000)


def json_write(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.partial.json')
    temp.write_text(json.dumps(data, indent=2)); os.replace(temp, path)


def conditions(seed, iteration, count=64):
    if seed not in STREAMS or not 200 <= iteration < 2000 or count != 64:
        raise ValueError('outside frozen continuation contract')
    begin = STREAMS[seed]+(iteration-200)*64
    return list(range(begin, begin+64))


def validate_parent(cp, seed):
    expected = dict(base_sha256=BASE_SHA, algorithm='categorical SMDP-PPO',
        gamma=.9947, lam=.99, clip=.05, epochs=5, actor_lr=1e-4, critic_lr=1e-3,
        minibatch=2048, state_dimension=74, horizon=32, sparse_binary_only=True,
        frozen_base=True, seed=seed, episodes_per_iteration=64, iterations=200,
        no_final200=True, length_train_seed_range=[400000,499999])
    if cp['iteration'] != 199: raise ValueError('parent is not completed round200')
    for name, value in expected.items():
        if cp['lineage'].get(name) != value: raise ValueError('parent scientific mismatch '+name)
    steps = {int(v['step']) for v in cp['actor_optimizer']['state'].values()}
    if steps != {1000}: raise ValueError('parent optimizer is not step1000')


def maximum_difference(a, b):
    if torch.is_tensor(a): return float((a-b).abs().max()) if a.numel() else 0.
    if isinstance(a, dict):
        if a.keys() != b.keys(): raise ValueError('state keys changed')
        return max((maximum_difference(a[k], b[k]) for k in a), default=0.)
    if isinstance(a, (list, tuple)):
        if len(a) != len(b): raise ValueError('state length changed')
        return max((maximum_difference(x,y) for x,y in zip(a,b)), default=0.)
    if a != b: raise ValueError('scalar optimizer metadata changed')
    return 0.


def pack_rollouts(path, episodes, update_rng):
    """Lossless arrays, with offsets retaining each complete episode."""
    flat = [t for e in episodes for t in e['transitions']]
    offsets = np.r_[0, np.cumsum([len(e['transitions']) for e in episodes])]
    arrays = {k:np.asarray([t[k] for t in flat]) for k in
              ['state','chunk','h','k','reward','done','log_prob','value']}
    arrays.update(offsets=offsets, seeds=np.array([e['seed'] for e in episodes]),
        controls=np.array([e['controls'] for e in episodes]),
        success=np.array([e['success'] for e in episodes]),
        max_stage=np.array([e['max_stage'] for e in episodes]),
        pose=np.array([e['pose'] for e in episodes]), update_rng=update_rng.cpu().numpy())
    temp = path.with_suffix('.partial.npz'); np.savez_compressed(temp, **arrays); os.replace(temp,path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--operation',required=True)
    p.add_argument('--seed',type=int,choices=[11,23,37],required=True)
    p.add_argument('--workers',type=int,default=16);p.add_argument('--benchmark-sizes',default='16,32')
    p.add_argument('--gate-only',action='store_true');p.add_argument('--resume')
    a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(a.seed)
    root=Path(a.root);evidence=root/'storage_management'/a.operation/f'PPO_seed{a.seed}'
    evidence.mkdir(parents=True,exist_ok=True)
    run=root/'runs/state-act-scale-v17'/f'PPO_seed{a.seed}';run.mkdir(parents=True,exist_ok=True)
    attempt=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:8]
    trace=evidence/attempt;trace.mkdir();weights=run/attempt;weights.mkdir()
    vendor=Path(__file__).resolve().parents[3]/'vendor/act_state_env'
    path=root/'runs/state-act-insertion-v16/base_seed11/step_010000.pt'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=BASE_SHA:raise RuntimeError('base hash changed')
    base,_=restore(path,'cuda')
    for parameter in base.parameters():parameter.requires_grad_(False)
    parent=root/f'runs/state-act-insertion-v16/PPO_seed{a.seed}/head_0199.pt'
    if hashlib.sha256(parent.read_bytes()).hexdigest()!=PARENTS[a.seed]:raise RuntimeError('parent SHA')
    old=torch.load(parent,map_location='cpu',weights_only=False);validate_parent(old,a.seed)
    lineage=dict(schema='state-act-scale-v17',role='FORMAL_CONTINUATION',parent_sha256=PARENTS[a.seed],
        parent_lineage=old['lineage'],base_sha256=BASE_SHA,seed=a.seed,iterations=2000,
        start_iteration=200,episodes_per_iteration=64,stream_start=STREAMS[a.seed],
        milestones=list(MILESTONES),development=list(range(500000,500100)),final200=False)
    head=LengthHead(base).cuda();ao=torch.optim.Adam(head.actor.parameters(),lr=1e-4)
    co=torch.optim.Adam(head.critic.parameters(),lr=1e-3)
    generator=torch.Generator(device='cuda').manual_seed(0)
    restore_head(parent,head,ao,co,generator)
    if not torch.equal(head.state_mean,base.state_mean) or not torch.equal(head.state_scale,base.state_scale):
        raise RuntimeError('normalizer changed')
    json_write(trace/'lineage.json',lineage)
    if a.gate_only:
        archived=root/f'storage_management/iota_rl_state_ACT_execution_20261128-172533/PPO_seed{a.seed}/rollout_0199.pt'
        previous=torch.load(archived,map_location='cpu',weights_only=False)
        states=torch.tensor(np.stack([t['state']for e in previous for t in e['transitions']][:64]),device='cuda')
        with torch.no_grad():
            reference=base.predict(states)
            batch_differences={str(n):float((torch.cat([base.predict(x)for x in states.split(n)])-reference).abs().max())for n in [1,16,32]}
        if max(batch_differences.values())>1e-4:raise RuntimeError('frozen inference batch discrepancy')
        pool=Pool(vendor,min(16,a.workers))
        try:
            before_base={k:v.clone()for k,v in base.state_dict().items()}
            episodes,timing=pool.collect(base,list(range(6000000+a.seed*1000,6000000+a.seed*1000+16)),
                                         'ppo',head,generator)
            gate_lineage={**lineage,'role':'ENGINEERING_GATE_NOT_PROMOTABLE'}
            snapshot(weights/'before.pt',head,ao,co,generator,199,gate_lineage)
            metrics=update(head,base,ao,co,episodes,generator)
            snapshot(weights/'expected.pt',head,ao,co,generator,200,gate_lineage)
            expected=torch.load(weights/'expected.pt',map_location='cuda',weights_only=False)
            restore_head(weights/'before.pt',head,ao,co,generator)
            update(head,base,ao,co,episodes,generator)
            differences=dict(head=maximum_difference(head.state_dict(),expected['head']),
                actor_optimizer=maximum_difference(ao.state_dict(),expected['actor_optimizer']),
                critic_optimizer=maximum_difference(co.state_dict(),expected['critic_optimizer']),
                generator=maximum_difference(generator.get_state(),expected['generator'].cpu()))
            if max(differences.values())>1e-6:raise RuntimeError('continuation next-update restore mismatch')
            if maximum_difference(base.state_dict(),before_base)!=0 or any(x.grad is not None for x in base.parameters()):
                raise RuntimeError('base changed')
            json_write(evidence/'gate.json',dict(status='PASS',attempt=attempt,differences=differences,
                metrics=metrics,timing=timing,parent_actor_step=1000,
                actor_step_after=sorted({int(v['step'])for v in ao.state_dict()['state'].values()}),
                frozen_base_exact=True,formal_data_used=False,batch_size_max_abs=batch_differences))
        finally:pool.close()
        return
    if a.resume:
        cp=restore_head(a.resume,head,ao,co,generator)
        if cp['lineage']!=lineage:raise RuntimeError('same-stage lineage mismatch')
        begin=cp['iteration']+1
    else:begin=200
    # Finite gate never substitutes its updated weights for the original parent.
    gate=json.loads((evidence/'gate.json').read_text())
    if gate['status']!='PASS':raise RuntimeError('no accepted continuation gate')
    pool=None
    if a.resume:
        chosen=json.loads((evidence/'topology.json').read_text())['selected']
    else:
        rates=[]
        for size in map(int,a.benchmark_sizes.split(',')):
            candidate=Pool(vendor,size)
            try:
                candidate.collect(base,list(range(5200000,5200000+size)),'16')
                measurements=[]
                for rep in range(2):
                    episodes,timing=candidate.collect(base,list(range(5100000+rep*64,5100000+(rep+1)*64)),'16')
                    measurements.append({**timing,'controls':sum(e['controls']for e in episodes)})
                rates.append(dict(workers=size,measurements=measurements,
                    median_batch_seconds=float(np.median([x['seconds']for x in measurements]))))
            finally:candidate.close()
        chosen=min(rates,key=lambda r:r['median_batch_seconds'])['workers']
        json_write(evidence/'topology.json',dict(selected=chosen,rows=rates,scope='diagnostic128conditions/layout; no scientific success counts'))
    pool=Pool(vendor,chosen);started=time.monotonic()
    def evaluate(completed,sha):
        report_path=evidence/f'development_{completed:04d}.json'
        report=json.loads(report_path.read_text())if report_path.exists()else dict(completed_iterations=completed,
            head_sha256=sha,base_sha256=BASE_SHA,seed=a.seed,methods={},final200=False)
        if report['head_sha256']!=sha:raise RuntimeError('development checkpoint mismatch')
        evaluation=Pool(vendor,16)
        try:
            for mode in ['1','4','8','16','25','32','uniform','ppo']:
                if mode in report['methods']:continue
                gen=torch.Generator(device='cuda').manual_seed(65536+a.seed)
                episodes,timing=evaluation.collect(base,list(range(500000,500100)),mode,
                    head if mode=='ppo'else None,gen)
                report['methods'][mode]={**summary(episodes),'timing':timing};json_write(report_path,report)
        finally:evaluation.close()
    try:
        if begin in MILESTONES and a.resume:evaluate(begin,hashlib.sha256(Path(a.resume).read_bytes()).hexdigest())
        for iteration in range(begin,2000):
            if time.monotonic()-started>12*3600:raise RuntimeError('12h safety ceiling, preserve recovery')
            tick=time.monotonic()
            episodes,timing=pool.collect(base,conditions(a.seed,iteration),'ppo',head,generator)
            rng=generator.get_state();metrics=update(head,base,ao,co,episodes,generator)
            if metrics['value_std']<1e-5:raise RuntimeError('critic became constant')
            raw=trace/f'rollout_{iteration:04d}.npz';raw_sha=pack_rollouts(raw,episodes,rng)
            completed=iteration+1;checkpoint=None
            if completed%10==0 or completed in MILESTONES:
                path=weights/f'head_{iteration:04d}.pt';sha=snapshot(path,head,ao,co,generator,iteration,lineage)
                checkpoint=dict(path=str(path.relative_to(root)),sha256=sha,iteration=iteration,
                                completed_iterations=completed,parent_sha256=PARENTS[a.seed])
                json_write(run/'latest.json',checkpoint)
            row=dict(iteration=iteration,completed_iterations=completed,additional_episodes=(completed-200)*64,
                metrics=metrics,timing=timing,raw_rollout=str(raw.relative_to(root)),raw_sha256=raw_sha,
                iteration_wall_seconds=time.monotonic()-tick,total_seconds=time.monotonic()-started,
                attempt=attempt,workers=chosen,checkpoint=checkpoint)
            json_write(trace/f'iteration_{iteration:04d}.json',row)
            json_write(evidence/'progress.json',row);print(json.dumps(row),flush=True)
            if completed in MILESTONES:
                evaluate(completed,checkpoint['sha256'])
        json_write(run/'COMPLETE.json',dict(completed_iterations=2000,additional_episodes=115200,
            seconds=time.monotonic()-started,milestone_evaluations=list(MILESTONES),final200=False))
    finally:pool.close()


if __name__=='__main__':main()
