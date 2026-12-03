"""Bounded native serving topology probe; all episodes excluded from science."""
import argparse,json,time,hashlib,copy
from pathlib import Path
import numpy as np
from iota_rl.visual_state.data import atomic_json
from .runtime import serving,NativePool


def fixed_microbatch_parity(reference,predicted):
    """Match row i%8, preserving intrinsic row-wise numerical behavior."""
    if reference.shape!=(8,50,14)or predicted.ndim!=3 or predicted.shape[1:]!=(50,14):
        raise ValueError('fixed microbatch reference shape')
    expected=np.tile(reference,(int(np.ceil(len(predicted)/8)),1,1))[:len(predicted)]
    return dict(max_abs=float(np.abs(predicted-expected).max()),
                intrinsic_row_spread=float(np.abs(reference-reference[:1]).max()),
                per_row_max_abs=np.abs(predicted-expected).max(axis=(1,2)).tolist())


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--operation',required=True)
    p.add_argument('--checkpoint',required=True);p.add_argument('--vendor',required=True)
    p.add_argument('--sizes',default='8,16,32');p.add_argument('--count',type=int,default=64);p.add_argument('--cold-count',type=int,default=64)
    p.add_argument('--baseline',help='reuse an already measured valid8-environment timing row')
    p.add_argument('--head',help='frozen trained horizon head for representative rollout timing')
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--reference-packet',help='archived source RGB/proprio NPZ for cross-instance acceptance')
    p.add_argument('--reference-prediction',help='archived source fixed microbatch8 prediction NPZ')
    a=p.parse_args();out=Path(a.root)/'storage_management'/a.operation
    report=dict(role='ENGINEERING_ONLY',checkpoint=str(a.checkpoint),rows=[],final200=False)
    start=time.monotonic();vla=serving(a.root,a.checkpoint);report['load_seconds']=time.monotonic()-start
    if bool(a.reference_packet)!=bool(a.reference_prediction):raise ValueError('paired source packet/prediction required')
    if a.reference_packet:
        packet=np.load(a.reference_packet);expected=np.load(a.reference_prediction)['prediction']
        images={k[4:]:packet[k]for k in packet.files if k.startswith('rgb_')}
        if set(images)!={'top','left_wrist','right_wrist'}:raise ValueError('source packet RGB views')
        # Warm the identical fixed microbatch before recording the comparison.
        args=([packet['robot']]*8,[images]*8,[3700000]*8,[0]*8)
        vla.predict(*args);actual=vla.predict(*args)
        parity=fixed_microbatch_parity(expected,actual)
        np.savez_compressed(out/'cross_instance_prediction.npz',prediction=actual)
        record=dict(**parity,packet_sha256=hashlib.sha256(Path(a.reference_packet).read_bytes()).hexdigest(),
                    prediction_sha256=hashlib.sha256(Path(a.reference_prediction).read_bytes()).hexdigest(),threshold=1e-4)
        record['status']='PASS'if record['max_abs']<=1e-4 else'FAIL'
        atomic_json(out/'source_packet_parity.json',record)
        if record['status']!='PASS':raise ValueError(f"cross-instance source packet parity: {record['max_abs']}")
    head=proxy=None
    if a.head:
        import torch
        torch.set_num_threads(2)
        from .horizon import fit_statistics,ChunkStatistics
        from iota_rl.state_act.ppo import LengthHead
        data=Path(a.root)/'data/visual-insertion-v19'
        stats=fit_statistics(data,json.loads((data/'manifest.json').read_text()))
        proxy=ChunkStatistics(stats['state'],stats['action'],'cuda');head=LengthHead(proxy).cuda()
        cp=torch.load(a.head,map_location='cuda',weights_only=False)
        if cp['lineage']['base_sha256']!=vla.checkpoint_sha256:raise ValueError('probe head/base')
        head.load_state_dict(cp['head']);head.eval()
        report['frozen_horizon_sha256']=hashlib.sha256(Path(a.head).read_bytes()).hexdigest()
    def collect(pool,count):
        if head is None:return pool.collect(vla,list(range(3700100,3700100+count)),'uniform')
        g=torch.Generator(device='cuda').manual_seed(91234)
        return pool.collect(vla,list(range(3700100,3700100+count)),'ppo',head,proxy,g)
    sizes=list(map(int,a.sizes.split(',')));reference=None;reference_obs=None
    previous=json.loads(Path(a.baseline).read_text())if a.baseline else None
    if previous and previous['checkpoint']!=str(a.checkpoint):raise ValueError('baseline checkpoint')
    for workers in sizes:
        pool=NativePool(a.vendor,workers)
        try:
            if reference_obs is None:
                pool.links[0].send(('reset',3700000));reference_obs=pool.receive(0)
                arrays=dict(robot=reference_obs['robot'],**{'rgb_'+k:v for k,v in reference_obs['images'].items()})
                np.savez_compressed(out/'frozen_input.npz',**arrays)
                report['frozen_input_sha256']=hashlib.sha256((out/'frozen_input.npz').read_bytes()).hexdigest()
            obs=reference_obs
            # Same real native RGB/proprio and per-condition noise across serving batches.
            if reference is None:
                reference=vla.predict([obs['robot']]*8,[obs['images']]*8,[3700000]*8,[0]*8)
                np.savez_compressed(out/'reference_prediction.npz',prediction=reference)
            robots=[obs['robot']]*workers;images=[obs['images']]*workers
            preds=vla.predict(robots,images,[3700000]*workers,[0]*workers)
            parity=fixed_microbatch_parity(reference,preds);diff=parity['max_abs']
            np.savez_compressed(out/f'prediction_{workers}.npz',prediction=preds)
            report.setdefault('parity',{})[str(workers)]=parity
            atomic_json(out/'parity_diagnostics.json',report['parity'])
            if diff>1e-4:raise ValueError(f'frozen-input batch parity {workers}: {diff}')
            if workers==8 and previous:
                row=copy.deepcopy(next(x for x in previous['rows']if x['workers']==8))
                row.update(reused_timing_source=str(a.baseline),batch_parity_max_abs=diff)
                report['rows'].append(row);atomic_json(out/'pi_topology.json',report);continue
            # Every slot must reset/render before the measured collection.
            cold,ct=collect(pool,max(workers,a.cold_count))
            measured=[collect(pool,a.count)for _ in range(a.repeats)]
            mature,mt=measured[-1]
            seconds=float(np.median([timing['seconds']for _,timing in measured]))
            row=dict(workers=workers,policy_copies=getattr(vla,'copies',1),batch_parity_max_abs=diff,cold=ct,mature=mt,
                mature_repeats=[timing for _,timing in measured],
                conditions_per_second=a.count/seconds,engineering_success=sum(e['success']for e in mature))
            report['rows'].append(row);atomic_json(out/'pi_topology.json',report)
        finally:pool.close()
    best=max(report['rows'],key=lambda r:r['conditions_per_second']);report['selected_workers']=best['workers']
    report['status']='PASS';atomic_json(out/'pi_topology.json',report)
    if hasattr(vla,'close'):vla.close()


if __name__=='__main__':main()
