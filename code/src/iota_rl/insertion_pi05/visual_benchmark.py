"""Real complete-rollout visual VLA throughput; all samples are engineering-only."""
import argparse,json,time,copy,subprocess
from pathlib import Path
import numpy as np
import torch
from .runtime import serving
from .estimated import EstimatedNativePool
from iota_rl.visual_state.data import atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--operation',required=True)
    p.add_argument('--checkpoint',required=True);p.add_argument('--estimator',required=True);p.add_argument('--vendor',required=True)
    p.add_argument('--output',required=True);p.add_argument('--workers',default='16,32');p.add_argument('--count',type=int,default=64);p.add_argument('--accepted-throughput',help='reuse accepted same-hardware topology after physical-card rebind; verify frozen prediction and a complete64 rollout')
    p.add_argument('--reference-assets',help='sealed packet/prediction assets when using the original full checkpoint')
    a=p.parse_args();torch.set_num_threads(2);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    sensor=EstimatedNativePool(a.vendor,1,a.estimator)
    try:
        sensor.links[0].send(('reset',6200000));packet=sensor.receive(0)
        sensor.prepare_observations([packet])
        sensor.links[0].send(('chunk',np.zeros((50,14)),1,.9947));next_packet=sensor.receive(0)
        sensor.prepare_observations([next_packet])
        atomic_json(out/'native_sensor_gate.json',dict(status='PASS',keys=sorted(next_packet),state_shape=list(next_packet['estimated_state'].shape),
            frame_steps=next_packet['frame_steps'].tolist(),object_truth_keys_absent=not bool({'oracle_state','env_state','pose','object_state'}&set(next_packet))))
    finally:sensor.close()
    started=time.monotonic();vla=serving(a.root,a.checkpoint)
    report=dict(role='ENGINEERING_ONLY',base_sha256=vla.checkpoint_sha256,load_seconds=time.monotonic()-started,rows=[],final200=False)
    try:
        assets=Path(a.reference_assets)if a.reference_assets else Path(a.checkpoint).parent.parent
        if (assets/'frozen_input.npz').exists():
            packet=np.load(assets/'frozen_input.npz');images={k[4:]:packet[k]for k in packet.files if k.startswith('rgb_')}
            args=([packet['robot']]*8,[images]*8,[3700000]*8,[0]*8)
            vla.predict(*args);actual=vla.predict(*args);reference=np.load(assets/'reference_prediction.npz')['prediction']
            diff=float(np.abs(actual-reference).max());np.savez_compressed(out/'frozen_prediction.npz',prediction=actual)
            names=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True)
            cross_hardware='RTX' in names
            report['source_reference']=dict(max_abs=diff,threshold=1e-4,status='PASS'if diff<=1e-4 else'DIFFERENCE',
                cross_hardware=cross_hardware,note='fresh visual branch; preserve diagnostic differences, use same-runtime controls; never a legacy continuation')
            atomic_json(out/'source_reference.json',report['source_reference'])
            if diff>1e-4 and not cross_hardware:raise ValueError('same-hardware source prediction parity')
        if a.accepted_throughput:
            accepted_path=Path(a.accepted_throughput);accepted=json.loads(accepted_path.read_text())
            if accepted.get('status')!='PASS'or accepted['base_sha256']!=vla.checkpoint_sha256 or accepted['selected_variant']not in ['serial','batched','overlap']:
                raise ValueError('accepted throughput identity')
            if not (accepted_path.parent/'frozen_prediction.npz').exists():raise ValueError('same-hardware frozen reference missing')
            local_reference=np.load(accepted_path.parent/'frozen_prediction.npz')['prediction']
            difference=float(np.abs(actual-local_reference).max())
            if difference>1e-4:raise ValueError('physical-card same-hardware prediction mismatch')
            n=accepted['selected_workers'];variant=accepted['selected_variant']
            if n not in list(map(int,a.workers.split(','))):raise ValueError('selected topology outside candidates')
            pool=EstimatedNativePool(a.vendor,n,a.estimator,batch_estimation=variant!='serial',overlap_inference=variant=='overlap')
            try:
                _,cold=pool.collect(vla,list(range(6210000,6210000+n)),'uniform')
                episodes,timing=pool.collect(vla,list(range(6210100,6210100+64)),'uniform')
            finally:pool.close()
            report.update(status='PASS',selected_workers=n,selected_variant=variant,selected_round64_seconds=timing['seconds'],
                accepted_throughput=str(accepted_path),relocation_max_abs=difference,
                relocation_validation=dict(cold=cold,mature=timing,engineering_success=sum(e['success']for e in episodes)),
                note='original two-repeat topology selection reused; this is one complete64 physical-card relocation check, not a new six-candidate search')
            atomic_json(out/'COMPLETE.json',report);return
        for n in map(int,a.workers.split(',')):

            pool=EstimatedNativePool(a.vendor,n,a.estimator)
            try:
                packets=[]
                for i in range(min(n,16)):
                    pool.links[i].send(('reset',6200000+i));packets.append(pool.receive(i))
                # Compare the actual same boundary packets before any rollout changes.
                pool.batch_estimation=True;pool.prepare_observations(copy.deepcopy(packets))
                records={};predictions={}
                for name,batch in [('serial',False),('batched',True)]:
                    samples=[];pool.batch_estimation=batch
                    for _ in range(3):
                        obs=copy.deepcopy(packets);t=time.monotonic();pool.prepare_observations(obs);samples.append(time.monotonic()-t)
                    predictions[name]=np.stack([p['estimated_state']for p in obs]);records[name]=samples
                diff=float(np.abs(predictions['serial']-predictions['batched']).max())
                if diff>1e-4:raise ValueError(f'estimator batch parity {diff}')
                row=dict(workers=n,policy_copies=getattr(vla,'copies',1),estimator_times=records,estimator_max_abs=diff,variants={})
                from concurrent.futures import ThreadPoolExecutor
                for name,batch,overlap in [('serial',False,False),('batched',True,False),('overlap',True,True)]:
                    if pool.inference_executor:pool.inference_executor.shutdown(wait=True)
                    pool.inference_executor=ThreadPoolExecutor(max_workers=1)if overlap else None;pool.batch_estimation=batch
                    cold,ct=pool.collect(vla,list(range(6200100,6200100+max(n,a.count))),'uniform')
                    timings=[];success=[]
                    for _ in range(2):
                        episodes,timing=pool.collect(vla,list(range(6200300,6200300+a.count)),'uniform')
                        timings.append(timing);success.append(sum(e['success']for e in episodes))
                    row['variants'][name]=dict(cold=ct,repeats=timings,engineering_success=success,median_seconds=float(np.median([t['seconds']for t in timings])))
                    atomic_json(out/'throughput.json',{**report,'current':row})
                report['rows'].append(row);atomic_json(out/'throughput.json',report)
            finally:pool.close()
        candidates=[(v['median_seconds'],r['workers'],name)for r in report['rows']for name,v in r['variants'].items()]
        seconds,workers,variant=min(candidates)
        report.update(status='PASS',selected_workers=workers,selected_variant=variant,selected_round64_seconds=seconds)
        atomic_json(out/'COMPLETE.json',report)
    finally:
        if hasattr(vla,'close'):vla.close()

if __name__=='__main__':main()
