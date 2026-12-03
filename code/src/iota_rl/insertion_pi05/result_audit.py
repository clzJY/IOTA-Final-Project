"""Validate frozen-head development rows before paired comparisons or reporting."""
from iota_rl.shared.statistics import paired

def audit_report(report, expected_round, base_sha256):
    if report.get('final200')is not False or report.get('round')!=expected_round or report.get('checkpoint_sha256')!=base_sha256:
        raise ValueError('development identity')
    if set(report['methods'])!={'25','50','uniform','ppo'}:raise ValueError('four complete controls required')
    vectors={};counts={}
    for mode,result in report['methods'].items():
        rows=result['rows']
        if result['completed']!=100 or len(rows)!=100 or {r['seed']for r in rows}!=set(range(3000000,3000100)):
            raise ValueError('exact matched100 conditions')
        by_seed={}
        for row in rows:
            hs,ks=row['requested_h'],row['actual_k']
            if row['success']not in [True,False,0,1]or len(hs)!=row['decisions']or len(hs)!=len(ks)or not hs:
                raise ValueError('binary success/decisions')
            if not all(isinstance(h,int)and isinstance(k,int)and 1<=k<=h<=50 for h,k in zip(hs,ks)):
                raise ValueError('requested/actual duration')
            if sum(ks)!=row['controls']or not 1<=row['controls']<=400 or (not row['success']and row['controls']!=400):
                raise ValueError('complete finite-task accounting')
            if mode in ['25','50']and any(h!=int(mode)for h in hs):raise ValueError('fixed baseline changed')
            by_seed[row['seed']]=int(row['success'])
        vector=[by_seed[s]for s in range(3000000,3000100)]
        if sum(vector)!=result['success']:raise ValueError('summary success mismatch')
        vectors[mode]=vector;counts[mode]=sum(vector)
    return dict(status='PASS',round=expected_round,conditions=100,successes=counts,
        comparisons={mode:paired(vectors['ppo'],vectors[mode])for mode in ['25','50','uniform']},
        note='shared100 development conditions; exploratory uncorrected comparisons, not final test')
