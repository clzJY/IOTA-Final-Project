#!/usr/bin/env python3
"""Reuse accepted ACT/PPO math with sensor-only estimated observations."""
import argparse
import sys
from pathlib import Path
import torch


def main():
    p=argparse.ArgumentParser();p.add_argument('--estimator',required=True)
    p.add_argument('--job',choices=['evaluate','campaign'],required=True)
    p.add_argument('--estimator-device',default='cuda')
    a,rest=p.parse_known_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    from iota_rl.visual_state.model import ObjectStateEstimator
    from iota_rl.visual_state.rollout import EstimatedPool
    cp=torch.load(a.estimator,map_location=a.estimator_device,weights_only=False)
    estimator=ObjectStateEstimator(cp['lineage']['frames'],2).to(a.estimator_device)
    estimator.load_state_dict(cp['model']);estimator.eval()
    for param in estimator.parameters():param.requires_grad_(False)
    if a.job=='evaluate':
        from iota_rl.state_act import evaluate as target
    else:
        from iota_rl.state_act import campaign as target
    target.Pool=lambda vendor,workers:EstimatedPool(vendor,workers,estimator)
    from iota_rl.visual_state.data import sha256
    sys.argv=[sys.argv[0],*rest,'--observation-label',
        'Measured robot48 + RGB-estimated objects26 in BOTH frozen ACT and horizon head; no object truth',
        '--estimator-sha256',sha256(a.estimator)]
    target.main()


if __name__=='__main__':main()
