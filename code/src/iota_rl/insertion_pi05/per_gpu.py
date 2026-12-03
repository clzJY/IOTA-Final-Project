"""Independent fixed-microbatch8 dispatch on every owned frozen VLA replica."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import wait
import time

import numpy as np
import torch

from .pipelined import PipelinedNativePool


class PerGpuCollector:
    def collect(self, vla, seeds, mode='25', head=None, proxy=None,
                generator=None, gamma=.9947):
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError('unique nonempty per-GPU conditions')
        if (not hasattr(vla, 'links') or len(vla.links) != vla.copies or
                getattr(vla, 'microbatch', None) != 8):
            raise ValueError('verified fixed-microbatch8 replicas required')
        if mode not in ['25', '50', 'uniform', 'ppo']:
            raise ValueError('per-GPU mode')
        if mode == 'ppo' and (head is None or proxy is None or generator is None):
            raise ValueError('PPO requires head, proxy and generator')
        pending = iter(seeds)
        active, waiting, futures = {}, {}, {}
        ready = deque()
        done = []
        started = time.monotonic()
        perception_before = self.perception_seconds
        gpu_seconds = [0.]*vla.copies
        gpu_inputs = [0]*vla.copies
        gpu_requests = [0]*vla.copies
        actor_seconds = coordinator_wait = 0.
        next_gpu = 0
        ready_since = None

        def reset(slot):
            try:
                seed = next(pending)
            except StopIteration:
                return
            active[slot] = dict(seed=seed, transitions=[], max_stage=0, pose=[])
            self.links[slot].send(('reset', seed))
            waiting[slot] = 'reset'

        def predict(gpu, inputs):
            pad = 8-len(inputs[0])
            padded = [values+[values[-1]]*pad for values in inputs]
            tick = time.monotonic()
            # Each link has exactly one owner future; no concurrent RPCs per pipe.
            vla.links[gpu].send(('predict', *padded))
            result = vla.receive(gpu)
            if result.shape != (8, 50, 14) or not np.isfinite(result).all():
                raise ValueError('per-GPU native output shape/finite')
            return result[:len(inputs[0])], time.monotonic()-tick

        for slot in range(min(len(self.links), len(seeds))):
            reset(slot)
        executor = ThreadPoolExecutor(max_workers=vla.copies)
        try:
            while active or futures:
                progressed = False
                for slot in list(waiting):
                    if not self.links[slot].poll():
                        continue
                    kind = waiting.pop(slot)
                    packet = self.receive(slot)
                    episode = active[slot]
                    if kind == 'reset':
                        episode['obs'] = packet
                        ready.append(slot)
                    else:
                        action = episode.pop('submitted')
                        episode['transitions'].append(dict(
                            state=action['state'], chunk=action['chunk'], h=action['h'],
                            log_prob=action['log_prob'], value=action['value'],
                            reward=packet['reward'], k=packet['k'], done=packet['done']))
                        episode['max_stage'] = max(episode['max_stage'], packet['max_stage'])
                        if packet['done']:
                            episode.update(success=packet['success'], controls=packet['controls'])
                            done.append(episode)
                            del active[slot]
                            reset(slot)
                        else:
                            episode['obs'] = packet
                            ready.append(slot)
                    progressed = True

                for gpu, (future, slots) in list(futures.items()):
                    if not future.done():
                        continue
                    chunks, elapsed = future.result()
                    del futures[gpu]
                    gpu_seconds[gpu] += elapsed
                    episodes = [active[slot] for slot in slots]
                    tick = time.monotonic()
                    if mode == 'ppo' or (mode == 'uniform' and head is not None):
                        device = next(head.parameters()).device
                        states = torch.as_tensor(np.stack([
                            e['obs'][self.policy_state_key] for e in episodes]),
                            dtype=torch.float32, device=device)
                        with torch.no_grad():
                            logits, values = head(states, proxy.normalize_action(
                                torch.as_tensor(chunks, dtype=torch.float32, device=device)))
                            if mode == 'ppo':
                                selected = torch.multinomial(logits.softmax(-1), 1,
                                    generator=generator).squeeze(-1)
                                hs = (selected+1).tolist()
                                logs = logits.log_softmax(-1).gather(1, selected[:, None]).squeeze(-1).tolist()
                            else:
                                hs = torch.randint(1, 51, (len(slots),), generator=generator,
                                    device=device).tolist()
                                logs = [-np.log(50)]*len(slots)
                        values = values.tolist()
                    else:
                        hs = [int(np.random.default_rng(np.random.SeedSequence([
                            99, e['seed'], len(e['transitions'])])).integers(1, 51))
                            if mode == 'uniform' else int(mode) for e in episodes]
                        logs, values = [0.]*len(slots), [0.]*len(slots)
                    if any(not 1 <= h <= 50 for h in hs):
                        raise ValueError('per-GPU requested horizon')
                    for i, slot in enumerate(slots):
                        observation = active[slot].pop('obs')
                        active[slot]['submitted'] = dict(
                            state=observation[self.policy_state_key], chunk=chunks[i],
                            h=hs[i], log_prob=logs[i], value=values[i])
                        self.links[slot].send(('chunk', chunks[i], hs[i], gamma))
                        waiting[slot] = 'chunk'
                    actor_seconds += time.monotonic()-tick
                    progressed = True

                if ready and ready_since is None:
                    ready_since = time.monotonic()
                cursor = next_gpu
                for offset in range(vla.copies):
                    gpu = (cursor+offset) % vla.copies
                    if gpu in futures or not ready:
                        continue
                    if (len(ready) < 8 and (waiting or futures) and
                            time.monotonic()-ready_since < .005):
                        continue
                    slots = [ready.popleft() for _ in range(min(8, len(ready)))]
                    episodes = [active[slot] for slot in slots]
                    inputs = ([e['obs']['robot'] for e in episodes],
                              [e['obs']['images'] for e in episodes],
                              [e['seed'] for e in episodes],
                              [len(e['transitions']) for e in episodes])
                    futures[gpu] = (executor.submit(predict, gpu, inputs), slots)
                    gpu_inputs[gpu] += len(slots)
                    gpu_requests[gpu] += 1
                    self.prepare_observations([e['obs'] for e in episodes])
                    next_gpu = (gpu+1) % vla.copies
                    progressed = True
                    if not ready:
                        ready_since = None
                if not progressed:
                    tick = time.monotonic()
                    if waiting:
                        wait([self.links[slot] for slot in waiting], timeout=.002)
                    else:
                        time.sleep(.001)
                    coordinator_wait += time.monotonic()-tick
            if len(done) != len(seeds) or {e['seed'] for e in done} != set(seeds):
                raise ValueError('per-GPU incomplete/duplicate conditions')
            if any(not e['transitions'] or not e['transitions'][-1]['done'] for e in done):
                raise ValueError('per-GPU incomplete episodes')
            return done, dict(
                seconds=time.monotonic()-started, inference_seconds=sum(gpu_seconds),
                inference_seconds_is_sum_of_parallel_replica_latencies=True,
                per_replica_request_seconds=gpu_seconds, per_replica_inputs=gpu_inputs,
                per_replica_requests=gpu_requests, actual_vla_inputs=sum(gpu_inputs),
                perception_seconds=self.perception_seconds-perception_before,
                actor_dispatch_seconds=actor_seconds, coordinator_wait_seconds=coordinator_wait,
                policy_copies=vla.copies, simulators=len(self.links), completed=len(done),
                fixed_microbatch=8, collector='independent_gpu_microbatch_v2',
                no_cross_round_prefetch=True, overlap_inference=True,
                inference_seconds_includes_perception=False,
                observation='measured robot48 + RGB-estimated object26; no object truth across pipe')
        finally:
            executor.shutdown(wait=True)


class PerGpuNativePool(PerGpuCollector, PipelinedNativePool):
    pass
