"""Paired fixed/random baselines; exact pinned VLA checkpoint, no head learning."""
import argparse
from pathlib import Path
from iota_rl.visual_state.data import atomic_json
from iota_rl.state_act.evaluate import summary
from .runtime import serving,NativePool


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--operation')
    p.add_argument('--vendor',required=True);p.add_argument('--output',required=True)
    p.add_argument('--count',type=int,default=16);p.add_argument('--seed-start',type=int,default=3000000)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--modes',default='25,50,uniform')
    p.add_argument('--head');p.add_argument('--head-seed',type=int,default=11)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    model=serving(a.root,a.checkpoint);pool=NativePool(a.vendor,a.workers)
    report=dict(step=model.step,checkpoint_sha256=model.checkpoint_sha256,methods={},
        task='Insertion pi05 image+robot14 fixedH50; fixed prompt; no object state to VLA',final200=False)
    head=proxy=generator=None
    if a.head:
        import json,torch
        from .horizon import ChunkStatistics,fit_statistics
        from iota_rl.state_act.ppo import LengthHead
        data=Path(a.root)/'data/visual-insertion-v19'
        stats=fit_statistics(data,json.loads((data/'manifest.json').read_text()))
        proxy=ChunkStatistics(stats['state'],stats['action'],'cuda')
        head=LengthHead(proxy).cuda();cp=torch.load(a.head,map_location='cuda',weights_only=False)
        if cp['lineage']['base_sha256']!=model.checkpoint_sha256:raise ValueError('head/base binding')
        head.load_state_dict(cp['head']);head.eval()
        generator=torch.Generator(device='cuda').manual_seed(65536+a.head_seed)
        report['length_head_observation']='privileged current state74 + predicted chunk; VLA remains RGB/proprio'
    try:
        for mode in a.modes.split(','):
            episodes,timing=pool.collect(model,list(range(a.seed_start,a.seed_start+a.count)),mode,
                head if mode=='ppo'else None,proxy,generator)
            report['methods'][mode]={**summary(episodes),'timing':timing}
            atomic_json(out/'summary.json',report)
    finally:
        pool.close()
        if hasattr(model,'close'):model.close()
    atomic_json(out/'COMPLETE.json',report)


if __name__=='__main__':main()
