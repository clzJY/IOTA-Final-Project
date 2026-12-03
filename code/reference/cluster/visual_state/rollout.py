"""Sensor-only simulator messages and estimated-state ACT integration.

The estimator lives once in the policy process. Simulator messages expose only
measured robot components and causal RGB; object truth never crosses this pipe.
Sparse reward/success are separate transition labels, never actor observations.
"""
import multiprocessing as mp
import traceback
from collections import deque
import numpy as np
import torch
from iota_rl.state_act.environment import Insertion
from iota_rl.state_act.rollout import Pool
from .data import ROBOT_INDEX, assemble_state


def sensor_worker(connection, vendor, frames):
    env = None; history = deque(maxlen=frames)
    def render():
        return np.stack([env.env.physics.render(height=224,width=224,camera_id=c) for c in ('top','angle')])
    def observation():
        return dict(robot=env.state[ROBOT_INDEX].copy(), images=np.stack(history))
    try:
        while True:
            msg = connection.recv()
            if msg[0] == 'close': break
            if msg[0] == 'reset':
                if env is not None: env.close()
                env = Insertion(vendor, msg[1]); history.clear()
                image = render()
                for _ in range(frames): history.append(image.copy())
                # No initial object-pose metadata is returned to the policy.
                connection.send({**observation(), 'pose':np.empty(0,dtype=np.float32)})
            elif msg[0] == 'chunk':
                _,chunk,requested,gamma = msg; total = 0.; max_stage = 0
                for j,action in enumerate(chunk[:requested]):
                    _,reward,done,stage = env.step(action)
                    total += gamma**j*reward; max_stage = max(max_stage,stage)
                    if j >= requested-frames or done: history.append(render())
                    if done: break
                connection.send({**observation(), 'reward':total, 'k':j+1, 'done':done,
                    'success':env.success,'steps':env.steps,'max_stage':max_stage})
            else: raise ValueError('sensor worker command')
    except BaseException:
        try: connection.send(dict(error=traceback.format_exc()))
        except (BrokenPipeError,EOFError): pass
    finally:
        if env is not None: env.close()
        connection.close()


class EstimatedPool(Pool):
    def __init__(self,vendor,workers,estimator):
        self.estimator = estimator.eval(); self.links = []; self.processes = []
        self.perception_seconds = 0.
        ctx = mp.get_context('spawn')
        for _ in range(workers):
            parent,child = ctx.Pipe()
            proc = ctx.Process(target=sensor_worker,args=(child,vendor,estimator.frames),daemon=True)
            proc.start(); child.close(); self.links.append(parent); self.processes.append(proc)

    def receive(self,slot):
        import time
        result = super().receive(slot); tick = time.monotonic()
        device = next(self.estimator.parameters()).device
        with torch.no_grad():
            objects = self.estimator.predict(torch.as_tensor(result.pop('images')[None],device=device))[0].cpu().numpy()
        result['state'] = assemble_state(result.pop('robot'),objects)
        self.perception_seconds += time.monotonic()-tick
        return result

    def collect(self,*args,**kwargs):
        before=self.perception_seconds
        episodes,timing=super().collect(*args,**kwargs)
        timing.update(perception_seconds=self.perception_seconds-before,estimator_copies=1,
            physics_and_reset_seconds_includes_perception=True,
            observation='measured48 + RGB-estimated26; no object truth crosses simulator pipe')
        return episodes,timing
