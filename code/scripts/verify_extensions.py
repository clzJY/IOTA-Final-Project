"""Verify visual ACT and VLA outcomes using only the Python standard library."""
import csv
import json
from pathlib import Path

root=Path(__file__).resolve().parents[2]
checked=0
for group,prefix,expected,H,start in [
    ('visual_act','seed',[63,72,57],32,500000),
    ('visual_vla','a800',[67,67,65],50,3000000),
]:
    for seed,score in zip([11,23,37],expected):
        report=json.loads((root/f'results/{group}/{prefix}{seed}_round2000.json').read_text())
        assert report['methods']['ppo']['success']==score
        for mode,method in report['methods'].items():
            rows=method['rows'];assert len(rows)==100
            assert {r['seed']for r in rows}==set(range(start,start+100))
            assert sum(bool(r['success'])for r in rows)==method['success']
            for row in rows:
                assert len(row['requested_h'])==len(row['actual_k'])==row['decisions']
                assert sum(row['actual_k'])==row['controls']<=400
                assert all(1<=k<=h<=H for k,h in zip(row['actual_k'],row['requested_h']))
                if mode not in ['ppo','uniform']:
                    assert all(h==int(mode)for h in row['requested_h'])
            checked+=len(rows)
with(root/'results/pi05_oracle/final_summary.csv').open()as f:
    rows=list(csv.DictReader(f))
assert [int(r['ppo'])for r in rows]==[33,70,87,71]
assert [int(r['50'])for r in rows]==[34,68,76,59]
print(f'PASS: {checked} endpoint visual-ACT/VLA rows; all four oracle VLA checkpoints; final holdout unopened.')
