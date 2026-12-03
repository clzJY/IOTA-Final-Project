"""Recompute the bundled development results with Python's standard library."""
import csv
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parents[2]
expected={200:[62,66,59],500:[68,65,60],1000:[63,68,73],2000:[78,80,74]}
checked=0
for milestone,successes in expected.items():
    for seed,expected_success in zip([11,23,37],successes):
        report=json.loads((root/f'results/development/seed{seed}_round{milestone}.json').read_text())
        assert report.get('final200',False)is False
        for mode,item in report['methods'].items():
            rows=item['rows'];assert len(rows)==100
            assert {row['seed']for row in rows}==set(range(500000,500100))
            assert sum(bool(row['success'])for row in rows)==item['success']
            for row in rows:
                assert bool(row['success'])==(row['max_stage']==4)
                assert len(row['requested_h'])==len(row['actual_k'])==row['decisions']
                assert sum(row['actual_k'])==row['controls']<=400
                assert all(1<=k<=h<=32 for k,h in zip(row['actual_k'],row['requested_h']))
                if mode not in ['uniform','ppo']:assert all(h==int(mode)for h in row['requested_h'])
            checked+=len(rows)
        assert report['methods']['ppo']['success']==expected_success
        assert report['methods']['32']['success']==61
checkpoints=root/'code/checkpoints'
if (checkpoints/'manifest.json').exists():
    manifest=json.loads((checkpoints/'manifest.json').read_text())
    present=[(checkpoints/name).exists() for name in manifest]
    if any(present) and not all(present):raise RuntimeError('Partial ACT asset bundle; request all files listed in manifest.json')
    if all(present):
        for name,item in manifest.items():assert hashlib.sha256((checkpoints/name).read_bytes()).hexdigest()==item['sha256']
    else:print('Checkpoint files not distributed; row verification continues without weights.')
print(f'PASS: {checked} unique-within-method complete development rows; final PPO78/80/74; inference hashes verified only when all assets are present.')
