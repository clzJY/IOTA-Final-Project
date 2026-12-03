"""One batched read-only policy, independent CPU simulators, full episodes."""
from __future__ import annotations
import multiprocessing as mp
import time
import traceback
import numpy as np
import torch
from .environment import Insertion


def worker(connection, vendor):
    env = None
    try:
        while True:
            msg = connection.recv()
            if msg[0] == 'close': break
            if msg[0] == 'reset':
                if env is not None: env.close()
                env = Insertion(vendor, msg[1])
                connection.send(dict(state=env.state, pose=env.pose))
            elif msg[0] == 'chunk':
                _, chunk, requested, gamma = msg
                total = 0.; max_stage = 0
                for j, action in enumerate(chunk[:requested]):
                    state, reward, done, stage = env.step(action)
                    total += gamma**j*reward; max_stage = max(max_stage, stage)
                    if done: break
                connection.send(dict(state=state, reward=total, k=j+1, done=done,
                                     success=env.success, steps=env.steps, max_stage=max_stage))
            else: raise ValueError(msg[0])
    except BaseException:
        try: connection.send(dict(error=traceback.format_exc()))
        except (BrokenPipeError, EOFError): pass
    finally:
        if env is not None: env.close()
        connection.close()


class Pool:
    def __init__(self, vendor, workers):
        self.links, self.processes = [], []
        ctx = mp.get_context('spawn')
        for _ in range(workers):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(child, vendor), daemon=True)
            proc.start(); child.close(); self.links.append(parent); self.processes.append(proc)

    def receive(self, slot):
        link = self.links[slot]
        if not link.poll(90): raise RuntimeError('simulator response timeout')
        result = link.recv()
        if 'error' in result: raise RuntimeError(result['error'])
        return result

    def close(self):
        for link in self.links:
            try: link.send(('close',))
            except (BrokenPipeError, EOFError, OSError): pass
        for proc in self.processes:
            proc.join(timeout=5)
            if proc.is_alive(): proc.terminate(); proc.join(timeout=5)
        for link in self.links: link.close()

    def collect(self, model, seeds, mode='uniform', head=None, generator=None,
                gamma=.9947, greedy=False):
        """Each supplied condition appears exactly once; no partial episode rows."""
        if len(set(seeds)) != len(seeds): raise ValueError('duplicate episode conditions')
        started = time.monotonic(); device = next(model.parameters()).device
        pending = iter(seeds); active = {}; complete = []
        def start(slot):
            try: seed = next(pending)
            except StopIteration: return False
            self.links[slot].send(('reset', int(seed)))
            reset = self.receive(slot)
            active[slot] = dict(seed=int(seed), state=reset['state'], transitions=[],
                                max_stage=0, started=time.monotonic(), pose=reset['pose'].tolist())
            return True
        for slot in range(min(len(self.links), len(seeds))): start(slot)
        infer_seconds = physics_seconds = 0.
        while active:
            slots = list(active)
            states = torch.as_tensor(np.stack([active[i]['state'] for i in slots]), device=device)
            tick = time.monotonic()
            with torch.no_grad():
                chunk = model.predict(states)
                if mode == 'ppo':
                    logits, values = head(states, model.normalize_action(chunk))
                    probability = logits.softmax(-1)
                    selected = probability.argmax(-1) if greedy else torch.multinomial(probability, 1, generator=generator).squeeze(-1)
                    log_prob = logits.log_softmax(-1).gather(1, selected[:, None]).squeeze(-1)
                    length = selected+1
                elif mode == 'uniform':
                    length = torch.randint(1, model.horizon+1, (len(slots),), device=device, generator=generator)
                    log_prob = states.new_full((len(slots),), -np.log(model.horizon))
                    values = head.value(states) if head is not None else states.new_zeros(len(slots))
                else:
                    h = int(mode)
                    if not 1 <= h <= model.horizon: raise ValueError('fixed h outside chunk')
                    length = torch.full((len(slots),), h, device=device)
                    log_prob = states.new_zeros(len(slots)); values = states.new_zeros(len(slots))
            chunks = chunk.cpu().numpy(); hs = length.cpu().tolist()
            logs = log_prob.cpu().tolist(); vs = values.cpu().tolist()
            infer_seconds += time.monotonic()-tick; tick = time.monotonic()
            for j, slot in enumerate(slots):
                self.links[slot].send(('chunk', chunks[j], hs[j], gamma))
            for j, slot in enumerate(slots):
                result = self.receive(slot); episode = active[slot]
                episode['transitions'].append(dict(state=episode['state'], chunk=chunks[j],
                    h=hs[j], log_prob=logs[j], value=vs[j], k=result['k'],
                    reward=result['reward'], done=result['done']))
                episode['max_stage'] = max(episode['max_stage'], result['max_stage'])
                episode['state'] = result['state']
                if result['done']:
                    episode.update(success=result['success'], controls=result['steps'],
                                   seconds=time.monotonic()-episode['started'], mode=mode)
                    del episode['started']; complete.append(episode); del active[slot]
                    start(slot)
            physics_seconds += time.monotonic()-tick
        assert len(complete) == len(seeds) and {r['seed'] for r in complete} == set(seeds)
        return complete, dict(seconds=time.monotonic()-started, inference_seconds=infer_seconds,
                              physics_and_reset_seconds=physics_seconds, policy_copies=1,
                              simulators=len(self.links), completed=len(complete))
