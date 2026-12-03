"""Oracle-observation SMDP-PPO for a frozen image/proprio insertion VLA.

This entry is prepared for the post-skill stage. It never changes VLA weights;
object state enters only this explicitly privileged length actor/critic.
"""
import argparse
import copy
import json
import os
import signal
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from iota_rl.visual_state.data import atomic_json,sha256
from iota_rl.state_act.ppo import LengthHead,update
from iota_rl.state_act.campaign import snapshot,restore_head
from iota_rl.state_act.scale import pack_rollouts
from iota_rl.state_act.evaluate import summary
from .runtime import serving,NativePool


class ChunkStatistics(nn.Module):
    def __init__(self,states,actions,device):
        super().__init__();self.horizon=50;self.config=dict(state_dim=74,action_dim=14)
        self.anchor=nn.Parameter(torch.zeros(1,device=device),requires_grad=False)
        for name,data in [('state',states),('action',actions)]:
            mean,scale=data
            self.register_buffer(name+'_mean',torch.as_tensor(mean,dtype=torch.float32,device=device))
            self.register_buffer(name+'_scale',torch.as_tensor(scale,dtype=torch.float32,device=device).clamp_min(.01))
    def normalize_action(self,chunk):return (chunk-self.action_mean)/self.action_scale


def fit_statistics(root,manifest):
    import h5py
    moments={k:[0,np.zeros(d),np.zeros(d)]for k,d in [('state',74),('action',14)]}
    for row in manifest['episodes']:
        if row['split']!='train' or not row['success']:continue
        with h5py.File(Path(root)/row['file'],'r')as f:
            for name,(n,total,squares)in list(moments.items()):
                x=f[name][:].astype(np.float64)
                moments[name]=[n+len(x),total+x.sum(0),squares+(x*x).sum(0)]
    return {k:(s/n,np.sqrt(np.maximum(q/n-(s/n)**2,0)))for k,(n,s,q)in moments.items()}


def cached_statistics(path,dataset_sha256):
    path=Path(path);meta=json.loads(path.with_suffix('.json').read_text())
    if meta['dataset_sha256']!=dataset_sha256 or meta['statistics_sha256']!=sha256(path)or not meta['training_only']:
        raise ValueError('training statistics identity')
    with np.load(path)as x:
        result={k:(x[k+'_mean'].copy(),x[k+'_scale'].copy())for k in ['state','action']}
    for k,d in [('state',74),('action',14)]:
        if any(v.shape!=(d,)or not np.isfinite(v).all()for v in result[k]):raise ValueError('statistics shape/finite')
    return result


def visual_conditions(iteration,seed,count=64):
    if not 0<=iteration<2000 or count!=64:raise ValueError('visual training budget')
    if seed==11:
        start=3300000+iteration*64 if iteration<200 else 4100000+(iteration-200)*64
    elif seed in [23,37]:start={23:5200000,37:5400000}[seed]+iteration*64
    else:raise ValueError('visual seed')
    return list(range(start,start+count))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--operation',required=True)
    p.add_argument('--checkpoint',required=True);p.add_argument('--vendor',required=True)
    p.add_argument('--output',required=True);p.add_argument('--evidence',required=True)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--seed',type=int,choices=[11,23,37],default=11)
    p.add_argument('--iterations',type=int,default=200);p.add_argument('--episodes',type=int,default=64)
    p.add_argument('--finite-only',action='store_true');p.add_argument('--resume')
    p.add_argument('--extend-from-iterations',type=int)
    p.add_argument('--development-output',help='milestone results, outside training evidence')
    p.add_argument('--resume-gate',action='store_true')
    p.add_argument('--resume-finite-only', action='store_true', help='restore-only readiness gate; no scientific rollout or development')
    p.add_argument('--estimator',help='frozen pose_f2 inference checkpoint; enables estimated observations')
    p.add_argument('--statistics',help='sealed training-only cached normalizers')
    p.add_argument('--stop-after',type=int,help='complete and save this many total rounds; keep schedule/lineage target')
    p.add_argument('--estimator-mode',choices=['serial','batched','overlap'],default='overlap')
    a=p.parse_args()
    if a.resume_finite_only and (not a.resume or not a.resume_gate or a.development_output):
        raise ValueError('resume-finite-only requires restore gate and no development output')
    if a.estimator and (a.extend_from_iterations or a.iterations!=2000 or a.episodes!=64):raise ValueError('visual branch is fresh total2000/global64')
    if a.stop_after is not None and not 0<a.stop_after<=a.iterations:raise ValueError('stop limit')
    if a.extend_from_iterations and (not a.resume or not a.development_output):
        raise ValueError('continuation requires parent and milestone output')
    stopping=[False]
    def request_stop(*_):stopping[0]=True
    signal.signal(signal.SIGTERM,request_stop)
    signal.signal(signal.SIGINT,request_stop)
    torch.set_num_threads(2);torch.manual_seed(a.seed)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);ev=Path(a.evidence);ev.mkdir(parents=True,exist_ok=True)
    def status(phase,**kw):atomic_json(ev/'status.json',dict(status=phase,pid=os.getpid(),updated_at=time.time(),**kw))
    status('LOADING_FROZEN_INSERTION_PI05');vla=serving(a.root,a.checkpoint)
    data=Path(a.root)/'data/visual-insertion-v19';manifest=json.loads((data/'manifest.json').read_text())
    if sha256(data/'manifest.json')!=vla.protocol['dataset_sha256']:raise ValueError('base dataset identity')
    statistics=cached_statistics(a.statistics,vla.protocol['dataset_sha256'])if a.statistics else fit_statistics(data,manifest)
    proxy=ChunkStatistics(statistics['state'],statistics['action'],'cuda')
    head=LengthHead(proxy).cuda();ao=torch.optim.Adam(head.actor.parameters(),lr=1e-4)
    co=torch.optim.Adam(head.critic.parameters(),lr=1e-3);g=torch.Generator(device='cuda').manual_seed(a.seed+100)
    lineage=dict(version=19,base_sha256=vla.checkpoint_sha256,base_step=vla.step,seed=a.seed,
        algorithm='online categorical SMDP-PPO',horizon=50,gamma=.9947,lam=.99,epochs=5,clip=.05,
        actor_lr=1e-4,critic_lr=1e-3,episodes_per_iteration=a.episodes,iterations=a.iterations,
        actor='privileged current state74 + normalized predicted50x14; no language',critic='privileged current state74',
        generator='frozen RGB+robot14 pi05; never receives oracle object state',sparse_binary_only=True,
        dataset_sha256=vla.protocol['dataset_sha256'],final200=False)
    if a.estimator:
        from .estimated import EstimatedNativePool
        lineage.update(version=23,actor='measured robot48 + RGB-estimated object26 + normalized predicted50x14',
            critic='measured robot48 + RGB-estimated object26',estimator_sha256=sha256(a.estimator),
            observation='causal two-frame top/angle; no object truth across simulator pipe',
            condition_stream='seed11 matched oracle; seed23/37 disjoint5200000/5400000')
        pool=EstimatedNativePool(a.vendor,a.workers,a.estimator,batch_estimation=a.estimator_mode!='serial',overlap_inference=a.estimator_mode=='overlap')
    else:pool=NativePool(a.vendor,a.workers)
    atomic_json(ev/'lineage.json',lineage);start=0
    atomic_json(ev/'runtime.json',dict(workers=a.workers,policy_copies=getattr(vla,'copies',1),
        resume=a.resume,source=str(Path(__file__).resolve()),torch_version=torch.__version__,
        observation=lineage.get('observation','RGB+robot14 generator; privileged current state74 horizon actor/critic'),
        trajectory_note='Serving topology may change floating point outputs and sampled trajectory assignment; scientific settings and condition IDs are unchanged.'))
    def development(round_number,path):
        report=dict(step=vla.step,checkpoint_sha256=vla.checkpoint_sha256,
            head_sha256=sha256(path),head_file=str(path),round=round_number,methods={},final200=False,
            observation=lineage.get('observation','oracle state only horizon head; frozen RGB+robot14 VLA'),primary_endpoint=2000)
        dev=Path(a.development_output)/f'round{round_number}'
        previous=dev/'summary.json'
        if previous.exists():
            old=json.loads(previous.read_text())
            if any(old[k]!=report[k]for k in ['step','checkpoint_sha256','head_sha256','round']):
                raise ValueError('milestone result/head binding')
            report=old
        for mode in ['25','50','uniform','ppo']:
            if mode in report['methods']:continue
            status('DEVELOPMENT100',iteration=round_number,target=a.iterations,
                method=mode,completed_methods=list(report['methods']))
            dg=torch.Generator(device='cuda').manual_seed(65536+a.seed)
            episodes,dt=pool.collect(vla,list(range(3000000,3000100)),mode,
                head if mode=='ppo' else None,proxy,dg)
            report['methods'][mode]={**summary(episodes),'timing':dt}
            atomic_json(dev/'summary.json',report)
        atomic_json(dev/'COMPLETE.json',report)
    try:
        if a.resume:
            path=Path(a.resume)
            cp=restore_head(a.resume,head,ao,co,g)
            if a.extend_from_iterations:
                from .scale_protocol import continuation,PARENT
                if a.extend_from_iterations!=PARENT or a.seed!=11:
                    raise ValueError('authorized scale stage is parent200 seed11')
                lineage=continuation(cp['lineage'],lineage,cp['iteration'],sha256(a.resume))
                atomic_json(ev/'lineage.json',lineage)
            elif cp['lineage']!=lineage:raise ValueError('PPO restore lineage')
            start=cp['iteration']+1
            if a.resume_gate:
                status('RESUME_NATIVE_GATE',iteration=start,target=a.iterations)
                original=out/'resume_original.pt';snapshot(original,head,ao,co,g,start-1,lineage)
                episodes,timing=pool.collect(vla,list(range(3800000+a.seed*32,3800000+a.seed*32+16)),'ppo',head,proxy,g)
                before=out/'resume_before_update.pt';snapshot(before,head,ao,co,g,start-1,lineage)
                update(head,proxy,ao,co,episodes,g)
                expected=copy.deepcopy(dict(head=head.state_dict(),actor=ao.state_dict(),critic=co.state_dict(),
                    generator=g.get_state(),torch_rng=torch.get_rng_state()))
                restore_head(before,head,ao,co,g);result=update(head,proxy,ao,co,episodes,g)
                from iota_rl.state_act.scale import maximum_difference
                actual=dict(head=head.state_dict(),actor=ao.state_dict(),critic=co.state_dict(),
                    generator=g.get_state(),torch_rng=torch.get_rng_state())
                diff=maximum_difference(expected,actual)
                if diff>1e-6:raise ValueError('resumed serving next-update restore')
                restore_head(original,head,ao,co,g)
                atomic_json(ev/'finite_gate.json',dict(status='PASS',role='RESUME_ENGINEERING_DISCARDED',
                    next_update_max_diff=diff,parent_iteration=start-1,timing=timing,metrics=result))
            if a.resume_finite_only:
                status('RESUME_FINITE_GATE_COMPLETE', iteration=start, target=a.iterations)
                return
            if a.development_output and (start in (500,1000,2000)or(a.estimator and start==200)):development(start,path)
        else:
            status('WARMING_CRITIC')
            seeds=list(range(3900000+a.seed*128,3900000+a.seed*128+128))
            warm,timing=pool.collect(vla,seeds,'uniform',head,proxy,g)
            if not any(e['success']for e in warm):raise RuntimeError('no sparse-success signal; do not scale length RL')
            values=update(head,proxy,ao,co,warm,g,epochs=20,critic_only=True)
            atomic_json(ev/'warmup.json',dict(metrics=values,timing=timing,episodes=summary(warm)))
            episodes,timing=pool.collect(vla,list(range(3800000+a.seed*32,3800000+a.seed*32+16)),'ppo',head,proxy,g)
            before=out/'finite_before.pt';snapshot(before,head,ao,co,g,-1,lineage)
            update(head,proxy,ao,co,episodes,g)
            expected=copy.deepcopy(dict(head=head.state_dict(),actor=ao.state_dict(),critic=co.state_dict(),generator=g.get_state(),torch_rng=torch.get_rng_state()))
            restore_head(before,head,ao,co,g);result=update(head,proxy,ao,co,episodes,g)
            from iota_rl.state_act.scale import maximum_difference
            actual=dict(head=head.state_dict(),actor=ao.state_dict(),critic=co.state_dict(),generator=g.get_state(),torch_rng=torch.get_rng_state())
            diff=maximum_difference(expected,actual)
            if diff>1e-6:raise ValueError('VLA horizon next-update restore')
            atomic_json(ev/'finite_gate.json',dict(status='PASS',next_update_max_diff=diff,metrics=result,timing=timing))
            if a.finite_only:status('FINITE_GATE_COMPLETE');return
            torch.manual_seed(a.seed);head=LengthHead(proxy).cuda()
            ao=torch.optim.Adam(head.actor.parameters(),lr=1e-4);co=torch.optim.Adam(head.critic.parameters(),lr=1e-3)
            g.manual_seed(a.seed+100)
            warm,_=pool.collect(vla,seeds,'uniform',head,proxy,g)
            update(head,proxy,ao,co,warm,g,epochs=20,critic_only=True)
        for iteration in range(start,a.iterations):
            tick=time.monotonic()
            if a.estimator:seeds=visual_conditions(iteration,a.seed,a.episodes)
            elif a.extend_from_iterations:
                from .scale_protocol import conditions
                seeds=conditions(iteration,a.episodes)
            else:
                first=3300000+{11:0,23:200000,37:400000}[a.seed]+iteration*a.episodes
                seeds=list(range(first,first+a.episodes))
            episodes,timing=pool.collect(vla,seeds,'ppo',head,proxy,g)
            rng=g.get_state().clone();result=update(head,proxy,ao,co,episodes,g)
            if result['value_std']<1e-5:raise ValueError('constant oracle VLA critic')
            pack_rollouts(ev/f'rollout_{iteration:04d}.npz',episodes,rng)
            atomic_json(ev/f'iteration_{iteration:04d}.json',dict(iteration=iteration,metrics=result,timing=timing))
            if (iteration+1)%10==0 or iteration+1==a.iterations or stopping[0]:
                path=out/f'head_{iteration:04d}.pt';digest=snapshot(path,head,ao,co,g,iteration,lineage)
                atomic_json(out/'latest.json',dict(path=str(path),sha256=digest,iteration=iteration))
            status('TRAINING',iteration=iteration+1,target=a.iterations,timing=timing,metrics=result,
                iteration_seconds=time.monotonic()-tick)
            if stopping[0]:
                status('PAUSED_AT_CHECKPOINT',iteration=iteration+1,target=a.iterations,checkpoint=str(path))
                return
            if a.development_output and (iteration+1 in (500,1000,2000)or(a.estimator and iteration+1==200)):
                development(iteration+1,path)
            if a.stop_after and a.stop_after<a.iterations and iteration+1>=a.stop_after:
                if (iteration+1)%10!=0:
                    path=out/f'head_{iteration:04d}.pt';digest=snapshot(path,head,ao,co,g,iteration,lineage)
                    atomic_json(out/'latest.json',dict(path=str(path),sha256=digest,iteration=iteration))
                status('PAUSED_AT_BUDGET_LIMIT',iteration=iteration+1,target=a.iterations,checkpoint=str(path));return
        atomic_json(ev/'COMPLETE.json',dict(iterations=a.iterations,checkpoint=str(path),final200=False))
        status('COMPLETE',iterations=a.iterations)
    finally:
        pool.close()
        if hasattr(vla,'close'):vla.close()


if __name__=='__main__':main()
