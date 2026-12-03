"""Frozen image/proprio VLA inference and batched independent insertion sims."""
import json
import multiprocessing as mp
from pathlib import Path
import sys
import traceback
import numpy as np


class Inference:
    def __init__(self, root, checkpoint):
        from iota_rl.visual_state.data import sha256
        self.root = Path(root); cp = Path(checkpoint)
        self.protocol = json.loads((cp.parent.parent/'protocol.json').read_text())
        cfg = self.protocol['cfg']; original = Path(cfg['root']).parent
        import os
        overrides=json.loads(Path(os.environ['IOTA_PI05_ASSET_MAP']).read_text())if os.environ.get('IOTA_PI05_ASSET_MAP')else{}
        def locate(s): return Path(overrides[s])if s in overrides else self.root.parent/Path(s).relative_to(original)
        self.cfg = cfg; source = locate(cfg['source'])
        sys.path[:0] = [str(self.root/'cache/openpi-client-012'),str(source/'src'),
                       str(source/'vendor/legacy_pi05_v1/openpi_src')]
        os.environ['OPENPI_DATA_HOME'] = str(locate(cfg['tokenizer']))
        os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
        import jax
        from flax import nnx,serialization
        from openpi.models.tokenizer import PaligemmaTokenizer
        from hanging_mug_research.joint_model import load_base,JointEngine,train_filter
        from .data import InsertionDataset
        self.tokenizer = PaligemmaTokenizer(200)
        self.adapter = object.__new__(InsertionDataset)
        self.adapter.statistics = self.protocol['normalization']
        metadata = json.loads((cp/'manifest.json').read_text())
        if sha256(cp.parent.parent/'protocol.json') != metadata['protocol_sha256']:
            raise ValueError('inference checkpoint binding')
        _,model,_ = load_base(locate(cfg['base']),42,mode='hybrid')
        export_path=cp/'inference_export.json'
        if export_path.exists():
            export=json.loads(export_path.read_text())
            if export['source_checkpoint_sha256']!=metadata['sha256']or sha256(cp/'params_only.msgpack')!=export['sha256']:
                raise ValueError('compact inference origin binding')
            payload=serialization.msgpack_restore((cp/'params_only.msgpack').read_bytes())
            if payload['source_checkpoint_sha256']!=metadata['sha256']:raise ValueError('compact payload origin')
            graph,template,self.frozen=nnx.split(model,train_filter('hybrid'),...)
            leaves,tree=jax.tree.flatten(template);values=payload['leaves']
            if len(leaves)!=len(values)or any(x.shape!=v.shape or x.dtype!=v.dtype for x,v in zip(leaves,values)):
                raise ValueError('compact inference parameter structure')
            self.params=jax.tree.unflatten(tree,[jax.device_put(v,jax.local_devices()[0])for v in values])
            del payload,template,leaves,values,model
        else:
            if sha256(cp/'state.msgpack')!=metadata['sha256']:raise ValueError('full inference checkpoint SHA')
            engine = JointEngine(model,cfg['recipe'],devices=(jax.local_devices()[0],))
            engine.restore(serialization.msgpack_restore((cp/'state.msgpack').read_bytes()))
            self.params = engine.host_state().params; self.frozen = engine.frozen; graph = engine.graph
            del engine,model
        self.infer = jax.jit(lambda params,frozen,obs,noise:
            nnx.merge(graph,params,frozen).sample_actions(jax.random.key(0),obs,num_steps=10,noise=noise))
        self.checkpoint_sha256 = metadata['sha256']; self.step = metadata['step']

    def predict(self, robots, images, seeds, decisions):
        import jax
        observations = [self.adapter.sensor_observation(r,im,self.tokenizer) for r,im in zip(robots,images)]
        obs = jax.tree.map(lambda *xs:np.concatenate(xs),*observations)
        # Per-condition, per-decision noise is independent of simulator batching.
        noise = np.stack([np.random.default_rng(np.random.SeedSequence([20261129,int(s),int(d)]))
            .standard_normal((50,32)).astype(np.float32) for s,d in zip(seeds,decisions)])
        actions = np.asarray(self.infer(self.params,self.frozen,obs,noise))
        result = np.stack([self.adapter.decode(a) for a in actions])
        if result.shape != (len(robots),50,14) or not np.isfinite(result).all():
            raise ValueError('native VLA inference')
        return result


def inference_server(connection,root,checkpoint,gpu):
    import os
    os.environ['CUDA_VISIBLE_DEVICES']=str(gpu)
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']='false'
    try:
        from .inference_binding import make_inference
        model=make_inference(root,checkpoint,Inference)
        connection.send(dict(protocol=model.protocol,checkpoint_sha256=model.checkpoint_sha256,step=model.step))
        while True:
            msg=connection.recv()
            if msg[0]=='close':break
            connection.send(model.predict(*msg[1:]))
    except BaseException:
        try:connection.send(dict(error=traceback.format_exc()))
        except (BrokenPipeError,EOFError):pass
    finally:connection.close()


class MultiInference:
    """Identical fixed-microbatch8 replicas, parallel requests, one central PPO."""
    def __init__(self,root,checkpoint,devices):
        self.links=[];self.processes=[];self.copies=len(devices);self.microbatch=8
        self.root=Path(root);self.checkpoint=checkpoint;self.devices=list(devices);self.extra_locks=[];self.last_spare_check=0.
        ctx=mp.get_context('spawn')
        try:
            for gpu in devices:
                parent,child=ctx.Pipe();proc=ctx.Process(target=inference_server,args=(child,root,checkpoint,gpu),daemon=True)
                proc.start();child.close();self.links.append(parent);self.processes.append(proc)
            metadata=[self.receive(i)for i in range(self.copies)]
            if any(x!=metadata[0]for x in metadata):raise ValueError('frozen replica checkpoint metadata mismatch')
            self.protocol=metadata[0]['protocol'];self.checkpoint_sha256=metadata[0]['checkpoint_sha256'];self.step=metadata[0]['step']
        except BaseException:self.close();raise
    def receive(self,index):
        if not self.links[index].poll(300):raise TimeoutError('frozen VLA replica')
        result=self.links[index].recv()
        if isinstance(result,dict)and'error'in result:raise RuntimeError(result['error'])
        return result
    def predict(self,robots,images,seeds,decisions):
        self.maybe_add_spare()
        count=len(robots);parts=[]
        for start in range(0,count,8):
            stop=min(start+8,count);pad=8-(stop-start)
            parts.append([x[start:stop]+[x[stop-1]]*pad for x in [robots,images,seeds,decisions]])
        outputs=[]
        for start in range(0,len(parts),self.copies):
            group=parts[start:start+self.copies]
            for i,args in enumerate(group):self.links[i].send(('predict',*args))
            outputs.extend(self.receive(i)for i in range(len(group)))
        return np.concatenate(outputs)[:count]
    def maybe_add_spare(self):
        import os,time,json,subprocess,fcntl,xml.etree.ElementTree as ET
        raw=os.environ.get('IOTA_PI_SPARE_GPU')
        if not raw or time.monotonic()-self.last_spare_check<30:return
        spec=json.loads(raw)
        if spec['gpu']in self.devices:return
        self.last_spare_check=time.monotonic()
        observed=subprocess.check_output(['nvidia-smi',f"--id={spec['gpu']}",'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        if observed!=spec['uuid']:raise ValueError('spare GPU identity')
        from gpu_display_owner import has_blocking_gpu_owner
        def available():
            doc=ET.fromstring(subprocess.check_output(['nvidia-smi','-q','-x',f"--id={spec['gpu']}"],text=True))
            return not has_blocking_gpu_owner(doc.findall('.//process_info'))
        if not available():return
        owner=(self.root/'.locks'/f"{spec['uuid']}.lock").open('a')
        try:fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:owner.close();return
        if not available():owner.close();return
        ctx=mp.get_context('spawn');parent,child=ctx.Pipe();proc=ctx.Process(target=inference_server,args=(child,self.root,self.checkpoint,spec['gpu']),daemon=True)
        index=len(self.links);proc.start();child.close();self.links.append(parent);self.processes.append(proc)
        event=dict(at=time.time(),gpu=spec['gpu'],uuid=spec['uuid'],role='FROZEN_INFERENCE_ONLY')
        try:
            metadata=self.receive(index)
            if metadata!=dict(protocol=self.protocol,checkpoint_sha256=self.checkpoint_sha256,step=self.step):raise ValueError('spare model metadata')
            assets=Path(self.checkpoint).parent.parent;packet=np.load(assets/'frozen_input.npz');images={k[4:]:packet[k]for k in packet.files if k.startswith('rgb_')}
            args=([packet['robot']]*8,[images]*8,[3700000]*8,[0]*8)
            self.links[0].send(('predict',*args));reference=self.receive(0)
            self.links[index].send(('predict',*args));actual=self.receive(index)
            difference=float(np.abs(actual-reference).max())
            if difference>1e-4:raise ValueError('spare fixed-microbatch prediction parity')
            self.devices.append(spec['gpu']);self.copies+=1;self.extra_locks.append(owner);event.update(status='ADOPTED',max_abs=difference,copies=self.copies)
        except BaseException as error:
            try:parent.send(('close',))
            except (BrokenPipeError,EOFError):pass
            proc.join(5)
            if proc.is_alive():proc.terminate();proc.join(5)
            parent.close();self.links.pop();self.processes.pop();owner.close();event.update(status='REJECTED_BEFORE_USE',error=repr(error))
        path=os.environ.get('IOTA_REPLICA_EVENTS')
        if path:
            with Path(path).open('a')as f:f.write(json.dumps(event)+'\n')

    def close(self):
        for link in self.links:
            try:link.send(('close',))
            except (BrokenPipeError,EOFError):pass
        for proc in self.processes:
            proc.join(10)
            if proc.is_alive():proc.terminate();proc.join(5)
        for link in self.links:link.close()
        for owner in self.extra_locks:owner.close()


def serving(root,checkpoint):
    import os
    devices=json.loads(os.environ.get('IOTA_PI_POLICY_GPUS','[]'))
    if devices:
        return MultiInference(root,checkpoint,devices)
    from .inference_binding import make_inference
    return make_inference(root,checkpoint,Inference)


def worker(connection,vendor):
    from iota_rl.state_act.environment import Insertion
    env = None
    def packet():
        p=env.env.physics
        return dict(robot=env.ts.observation['qpos'].copy(),oracle_state=env.state.copy(),
            images={c:p.render(height=224,width=224,camera_id=c) for c in ('top','left_wrist','right_wrist')})
    try:
        while True:
            msg=connection.recv()
            if msg[0]=='close':break
            if msg[0]=='reset':
                if env is not None:env.close()
                env=Insertion(vendor,msg[1]);connection.send(packet())
            elif msg[0]=='chunk':
                _,actions,h,gamma=msg;reward=0.;stage_max=0
                for j,a in enumerate(actions[:h]):
                    _,r,done,stage=env.step(a);reward+=gamma**j*r;stage_max=max(stage_max,stage)
                    if done:break
                connection.send({**packet(),'reward':reward,'done':done,'k':j+1,
                    'success':env.success,'controls':env.steps,'max_stage':stage_max})
            else:raise ValueError('VLA simulator message')
    except BaseException:
        try:connection.send(dict(error=traceback.format_exc()))
        except (BrokenPipeError,EOFError):pass
    finally:
        if env is not None:env.close()
        connection.close()


class NativePool:
    def __init__(self,vendor,workers):
        self.links=[];self.processes=[];ctx=mp.get_context('spawn')
        for _ in range(workers):
            parent,child=ctx.Pipe();p=ctx.Process(target=worker,args=(child,vendor),daemon=True)
            p.start();child.close();self.links.append(parent);self.processes.append(p)
    def receive(self,slot):
        if not self.links[slot].poll(180):raise TimeoutError('VLA simulator')
        x=self.links[slot].recv()
        if 'error'in x:raise RuntimeError(x['error'])
        return x
    def close(self):
        for p in self.links:
            try:p.send(('close',))
            except (BrokenPipeError,EOFError):pass
        for p in self.processes:
            p.join(5)
            if p.is_alive():p.terminate();p.join(5)
        for p in self.links:p.close()
    def collect(self,vla,seeds,mode='25',head=None,proxy=None,generator=None,gamma=.9947):
        import time,torch
        if len(set(seeds))!=len(seeds):raise ValueError('duplicate conditions')
        pending=iter(seeds);active={};done=[];started=time.monotonic();infer_seconds=0.
        def start(slot):
            try:seed=next(pending)
            except StopIteration:return
            self.links[slot].send(('reset',seed));obs=self.receive(slot)
            active[slot]=dict(seed=seed,obs=obs,transitions=[],max_stage=0,pose=[])
        for slot in range(min(len(self.links),len(seeds))):start(slot)
        while active:
            slots=list(active);episodes=[active[s]for s in slots];tick=time.monotonic()
            # Pad fixed serving batch to avoid recompilation for shrinking tails.
            padded=episodes+[episodes[-1]]*(len(self.links)-len(episodes))
            inputs=([e['obs']['robot']for e in padded],[e['obs']['images']for e in padded],
                [e['seed']for e in padded],[len(e['transitions'])for e in padded])
            executor=getattr(self,'inference_executor',None)
            future=executor.submit(vla.predict,*inputs)if executor else None
            if hasattr(self,'prepare_observations'):self.prepare_observations([e['obs']for e in episodes])
            chunks=(future.result()if future else vla.predict(*inputs))[:len(episodes)]
            infer_seconds+=time.monotonic()-tick
            if mode=='ppo' or (mode=='uniform'and head is not None):
                device=next(head.parameters()).device
                # MuJoCo exposes float64 state; PPO uses float32 parameters.
                states=torch.as_tensor(np.stack([e['obs'][getattr(self,'policy_state_key','oracle_state')]for e in episodes]),dtype=torch.float32,device=device)
                with torch.no_grad():
                    logits,values=head(states,proxy.normalize_action(torch.as_tensor(chunks,dtype=torch.float32,device=device)))
                    if mode=='ppo':
                        selected=torch.multinomial(logits.softmax(-1),1,generator=generator).squeeze(-1)
                        hs=(selected+1).tolist();logs=logits.log_softmax(-1).gather(1,selected[:,None]).squeeze(-1).tolist()
                    else:
                        hs=torch.randint(1,51,(len(episodes),),generator=generator,device=device).tolist();logs=[-np.log(50)]*len(episodes)
                values=values.tolist()
            else:
                hs=[int(np.random.default_rng(np.random.SeedSequence([99,e['seed'],len(e['transitions'])])).integers(1,51))if mode=='uniform'else int(mode)for e in episodes]
                logs=[0.]*len(episodes);values=[0.]*len(episodes)
            if any(not 1<=h<=50 for h in hs):raise ValueError('requested horizon')
            for i,slot in enumerate(slots):self.links[slot].send(('chunk',chunks[i],hs[i],gamma))
            for i,slot in enumerate(slots):
                result=self.receive(slot);e=active[slot]
                e['transitions'].append(dict(state=e['obs'][getattr(self,'policy_state_key','oracle_state')],chunk=chunks[i],h=hs[i],
                    log_prob=logs[i],value=values[i],reward=result['reward'],k=result['k'],done=result['done']))
                e['max_stage']=max(e['max_stage'],result['max_stage']);e['obs']=result
                if result['done']:
                    e.update(success=result['success'],controls=result['controls']);del e['obs']
                    done.append(e);del active[slot];start(slot)
        if {e['seed']for e in done}!=set(seeds):raise ValueError('incomplete conditions')
        return done,dict(seconds=time.monotonic()-started,inference_seconds=infer_seconds,
            policy_copies=getattr(vla,'copies',1),simulators=len(self.links),completed=len(done),generator_inputs='RGB+robot14; oracle state only length head/log labels')
