"""Causal visual-state VLA rollouts. No object truth crosses the simulator pipe."""
from collections import deque
import multiprocessing as mp
import traceback,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from .runtime import NativePool
from iota_rl.state_act.environment import Insertion
from iota_rl.visual_state.data import ROBOT_INDEX,assemble_state
from iota_rl.visual_state.model import ObjectStateEstimator


def sensor_worker(connection,vendor):
    env=None;history=deque(maxlen=2);frame_steps=deque(maxlen=2)
    def render():return np.stack([env.env.physics.render(height=224,width=224,camera_id=c)for c in ['top','angle']])
    def append_frame():history.append(render());frame_steps.append(env.steps)
    def packet():
        return dict(robot=env.ts.observation['qpos'].copy(),robot48=env.state[ROBOT_INDEX].copy(),
            pose_images=np.stack(history),frame_steps=np.array(frame_steps),controls=env.steps,
            images={'top':history[-1][0],**{c:env.env.physics.render(height=224,width=224,camera_id=c)for c in ['left_wrist','right_wrist']}})
    try:
        while True:
            msg=connection.recv()
            if msg[0]=='close':break
            if msg[0]=='reset':
                if env is not None:env.close()
                env=Insertion(vendor,msg[1]);history.clear();frame_steps.clear();append_frame()
                history.append(history[0].copy());frame_steps.append(0);connection.send(packet())
            elif msg[0]=='chunk':
                _,actions,h,gamma=msg;reward=0.;stage_max=0
                for j,action in enumerate(actions[:h]):
                    _,r,done,stage=env.step(action);reward+=gamma**j*r;stage_max=max(stage_max,stage)
                    if j>=h-2 or done:append_frame()
                    if done:break
                connection.send({**packet(),'reward':reward,'done':done,'k':j+1,'success':env.success,'max_stage':stage_max})
            else:raise ValueError('visual VLA simulator command')
    except BaseException:
        try:connection.send(dict(error=traceback.format_exc()))
        except (BrokenPipeError,EOFError):pass
    finally:
        if env is not None:env.close()
        connection.close()


class EstimatedNativePool(NativePool):
    policy_state_key='estimated_state'
    def __init__(self,vendor,workers,estimator_path,device='cuda',batch_estimation=True,overlap_inference=True):
        cp=torch.load(estimator_path,map_location='cpu',weights_only=False)
        if cp['lineage']['frames']!=2 or cp['lineage']['cameras']!=['top','angle']:raise ValueError('pose_f2 input contract')
        self.estimator=ObjectStateEstimator(2,2);self.estimator.load_state_dict(cp['model'],strict=True)
        self.estimator.to(device).eval();self.estimator.requires_grad_(False)
        self.perception_seconds=0.;self.batch_estimation=batch_estimation
        self.inference_executor=ThreadPoolExecutor(max_workers=1)if overlap_inference else None
        self.links=[];self.processes=[];ctx=mp.get_context('spawn')
        for _ in range(workers):
            parent,child=ctx.Pipe();p=ctx.Process(target=sensor_worker,args=(child,vendor),daemon=True)
            p.start();child.close();self.links.append(parent);self.processes.append(p)

    def prepare_observations(self,packets):
        pending=[p for p in packets if self.policy_state_key not in p]
        if not pending:return
        for p in pending:
            if any(k in p for k in ['oracle_state','env_state','pose','object_state']):raise ValueError('object truth in visual policy pipe')
            steps=p['frame_steps'];control=p['controls']
            if tuple(steps)!=(0,0)and not p.get('done',False)and tuple(steps)!=(control-1,control):raise ValueError('noncausal or mismatched image history')
            if int(steps[-1])!=control:raise ValueError('RGB/proprio time mismatch')
        device=next(self.estimator.parameters()).device;tick=time.monotonic()
        groups=[pending]if self.batch_estimation else [[p]for p in pending]
        for group in groups:
            images=torch.as_tensor(np.stack([p['pose_images']for p in group]),device=device)
            with torch.no_grad():objects=self.estimator.predict(images).float().cpu().numpy()
            for p,obj in zip(group,objects):
                p[self.policy_state_key]=assemble_state(p['robot48'],obj)
                # Raw history is no longer needed for this immutable boundary packet.
                del p['pose_images']
        self.perception_seconds+=time.monotonic()-tick

    def collect(self,*args,**kwargs):
        before=self.perception_seconds;episodes,timing=super().collect(*args,**kwargs)
        timing.update(generator_inputs='RGB+robot14; measured robot48 plus estimated object26 only horizon actor/critic',
            perception_seconds=self.perception_seconds-before,estimator_calls='batched'if self.batch_estimation else'per-slot',
            inference_seconds_includes_perception=True,overlap_inference=self.inference_executor is not None,
            observation='measured robot48 + RGB-estimated object26; actor and critic; no object truth across pipe')
        return episodes,timing

    def close(self):
        try:super().close()
        finally:
            if self.inference_executor:self.inference_executor.shutdown(wait=True)
