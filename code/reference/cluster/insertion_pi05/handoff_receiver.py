"""Pre-gate on a completed target, then receive one quiescent full PPO chain."""
import argparse,datetime,fcntl,hashlib,json,os,secrets,signal,sys,time
from pathlib import Path
from .handoff_protocol import project_relative,validate_transfer
from .replicated import serving
from .per_gpu import PerGpuNativePool
from . import async_benchmark,estimated,horizon
from iota_rl.visual_state.data import atomic_json

class Borrowed:
    def __init__(self,owner):self.owner=owner
    def __getattr__(self,name):return getattr(self.owner,name)
    def close(self):pass

def call(main,args):
    argv=sys.argv;signals={s:signal.getsignal(s)for s in [signal.SIGTERM,signal.SIGINT]}
    try:sys.argv=['handoff',*args];main()
    finally:
        sys.argv=argv
        for s,handler in signals.items():signal.signal(s,handler)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--operation',required=True);p.add_argument('--spec',required=True);a=p.parse_args();root=Path(a.root);op=root/'storage_management'/a.operation;spec=json.loads(Path(a.spec).read_text());j=spec['plan_job'];os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:spec['cpu_affinity_limit']]);role=j['role'];name='cloud251_seed37';stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');trace=op/f'receiver_{role}'/stamp;trace.mkdir(parents=True);out=root/f'runs/pi05-visual-v23/seed37/{stamp}';out.mkdir(parents=True);lock=(op/f'receiver_{role}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);ev=root/'storage_management'/spec['source_operation']/name;canonical=False
    def status(phase,**kw):
        s=dict(phase=phase,pid=os.getpid(),child=os.getpid(),job=name,role=role,at=time.time(),trace=str(trace),output=str(out),operation=str(op),controller_script='iota_rl.insertion_pi05.handoff_receiver',devices=j['devices'],**kw);atomic_json(op/f'{role}_receiver_status.json',s)
        if canonical:atomic_json(ev/'controller_status.json',s)
    assets=Path(j['assets'].format(root=root));cp=Path(j['checkpoint_override'].format(root=root));parent=root/project_relative(spec['probe_parent']);vendor=Path(__file__).resolve().parents[3]/'vendor/act_state_env'
    if hashlib.sha256(parent.read_bytes()).hexdigest()!=spec['probe_parent_sha256']:raise ValueError('probe complete parent SHA')
    os.environ.update(IOTA_PI_REPLICAS_PER_GPU='1',IOTA_PIPELINE_WIDTH='8');status('PRELOADING_RECEIVER');vla=None;slot=None
    try:
        vla=serving(root,cp)
        async_benchmark.serving=lambda *args:Borrowed(vla);status('RECEIVER_SOURCE_AND_THROUGHPUT_GATE')
        common=['--root',str(root),'--operation',a.operation,'--checkpoint',str(cp),'--vendor',str(vendor),'--estimator',str(assets/'pose_f2_inference.pt'),'--statistics',str(assets/'statistics.npz')]
        call(async_benchmark.main,[*common,'--head',str(parent),'--output',str(trace/'benchmark'),'--reference-assets',str(assets),'--reference-prediction',str(assets/'reference_prediction.npz'),'--variants',json.dumps([{'collector':'per_gpu','workers':64,'width':8}])])
        estimated.EstimatedNativePool=PerGpuNativePool;horizon.serving=lambda *args:Borrowed(vla)
        native=['--workers','64','--estimator-mode','overlap','--seed','37','--iterations','2000','--episodes','64','--resume-gate']
        status('RECEIVER_RESTORE_GATE');call(horizon.main,[*common,*native,'--resume',str(parent),'--resume-finite-only','--output',str(out/'receiver_readiness'),'--evidence',str(trace/'receiver_finite')])
        gate=json.loads((trace/'receiver_finite/finite_gate.json').read_text());benchmark=json.loads((trace/'benchmark/COMPLETE.json').read_text());source=json.loads((trace/'benchmark/source_reference.json').read_text())
        if gate['status']!='PASS'or gate['next_update_max_diff']>1e-6 or source['status']!='PASS':raise ValueError('receiver readiness gate')
        ready=dict(ready_token=secrets.token_hex(16),target_role=role,probe_iteration=spec['probe_iteration'],trace=str(trace),output=str(out),pid=os.getpid(),measured_round64_seconds=benchmark['selected_round64_seconds'],native_update_max_diff=gate['next_update_max_diff'],source_per_replica_max_abs=source['per_replica_max_abs']);atomic_json(op/f'{role}_RECEIVER_READY.json',ready);status('READY_SOURCE_STILL_RUNNING');deadline=time.monotonic()+1800;transfer=op/f'{role}_TRANSFER_PARENT.json'
        while not transfer.exists():
            if(op/f'{role}_ABORT_RECEIVER.json').exists():status('ABORTED_BEFORE_SOURCE_STOP');return
            if time.monotonic()>deadline:raise TimeoutError('no source transfer after receiver readiness; release idle models')
            time.sleep(2)
        m=json.loads(transfer.read_text());validate_transfer(m,ready);parent=root/project_relative(m['parent_path'])
        if hashlib.sha256(parent.read_bytes()).hexdigest()!=m['parent_sha256']:raise ValueError('latest transferred parent SHA')
        slot=(ev/'controller.lock').open('a');fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        atomic_json(trace/'continuation.json',dict(parent=str(parent),parent_sha256=m['parent_sha256'],parent_iteration=m['parent_iteration'],previous_controller=m['old_status'],same_global64=True,total_rounds=2000,no_cross_round_prefetch=True));atomic_json(trace/'migration.json',m);canonical=True;status('HANDOFF_CONTINUOUS2000')
        call(horizon.main,[*common,*native,'--resume',str(parent),'--output',str(out),'--evidence',str(trace/'formal'),'--development-output',str(root/'evaluations/pi05-visual-v23/seed37')])
        complete=json.loads((trace/'formal/COMPLETE.json').read_text());status('COMPLETE');atomic_json(ev/'COMPLETE.json',dict(iterations=complete['iterations'],trace=str(trace),final200=False));atomic_json(op/f'{role}_HANDOFF_COMPLETE.json',dict(status='COMPLETE',trace=str(trace)))
    except BaseException as e:status('ERROR',error=repr(e));raise
    finally:
        try:
            if vla is not None:vla.close()
        finally:
            if slot is not None:slot.close()
            lock.close()

if __name__=='__main__':main()
