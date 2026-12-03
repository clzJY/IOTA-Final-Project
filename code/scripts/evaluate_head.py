"""Evaluate supplied inference-only assets; never opens the locked final test."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from iota_rl.state_act.model import restore
from iota_rl.state_act.ppo import LengthHead
from iota_rl.state_act.rollout import Pool
from iota_rl.state_act.evaluate import summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,choices=[11,23,37],default=11)
    parser.add_argument('--checkpoint-dir',default='checkpoints')
    parser.add_argument('--output',required=True)
    parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--count',type=int,default=100)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--modes',nargs='+',choices=['1','4','8','16','25','32','uniform','ppo'],
                        default=['1','4','8','16','25','32','uniform','ppo'])
    args=parser.parse_args();torch.set_num_threads(2)
    if not 1<=args.count<=100:
        parser.error('--count must be 1..100 within the declared development pool')
    assets=Path(args.checkpoint_dir);manifest=json.loads((assets/'manifest.json').read_text())
    base_path=assets/'base_ACT_10k.pt';head_path=assets/f'head_seed{args.seed}_round2000.pt'
    for path in [base_path,head_path]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest[path.name]['sha256']:
            raise RuntimeError('inference asset hash mismatch: '+str(path))
    base,_=restore(base_path,args.device)
    for p in base.parameters():p.requires_grad_(False)
    cp=torch.load(head_path,map_location=args.device,weights_only=False)
    head=LengthHead(base).to(args.device);head.load_state_dict(cp['head']);head.eval()
    report=dict(seed=args.seed,final_test=False,methods={},source_training_head_sha256=cp['source_training_sha256'])
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    vendor=Path(__file__).resolve().parents[1]/'vendor/act_state_env'
    pool=Pool(vendor,args.workers)
    try:
        for mode in args.modes:
            generator=torch.Generator(device=args.device).manual_seed(65536+args.seed)
            episodes,timing=pool.collect(base,list(range(500000,500000+args.count)),mode,
                head if mode=='ppo'else None,generator)
            report['methods'][mode]={**summary(episodes),'timing':timing}
            (output/'summary.json').write_text(json.dumps(report,indent=2))
            print(mode,report['methods'][mode]['success'],'/',args.count,flush=True)
    finally:pool.close()


if __name__=='__main__':main()
