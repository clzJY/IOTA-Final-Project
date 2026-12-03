"""Overlap frozen VLA requests with independent, causal simulator cohorts."""
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import wait
import os
import time

import numpy as np
import torch

from .estimated import EstimatedNativePool


class PipelineCollector:
    """One on-policy batch, one inference dispatcher, no cross-round prefetch."""

    def collect(self, vla, seeds, mode='25', head=None, proxy=None,
                generator=None, gamma=.9947):
        if len(set(seeds)) != len(seeds) or not seeds:
            raise ValueError('unique nonempty pipeline conditions')
        width = self.cohort_width
        if width < 1 or len(self.links) % width:
            raise ValueError('pipeline cohort width must divide workers')
        if mode not in ['25', '50', 'uniform', 'ppo']:
            raise ValueError('pipeline mode')
        if mode == 'ppo' and (head is None or proxy is None or generator is None):
            raise ValueError('PPO requires head, proxy and generator')
        pending = iter(seeds)
        active, waiting = {}, {}
        groups = [list(range(i, i+width)) for i in range(0, len(self.links), width)]
        done = []
        started = time.monotonic()
        perception_before = self.perception_seconds
        inference_seconds = actor_seconds = idle_seconds = 0.
        requests = actual_inputs = 0
        future, in_flight = None, None

        def reset(slot):
            try:
                seed = next(pending)
            except StopIteration:
                return
            active[slot] = dict(seed=seed, transitions=[], max_stage=0, pose=[])
            self.links[slot].send(('reset', seed))
            waiting[slot] = 'reset'

        def predict(inputs):
            tick = time.monotonic()
            chunks = vla.predict(*inputs)
            return chunks, time.monotonic()-tick

        # All resets are submitted before waiting; model loading remains separate.
        for slot in range(min(len(self.links), len(seeds))):
            reset(slot)
        executor = ThreadPoolExecutor(max_workers=1)
        try:
            while active or future is not None:
                progressed = False
                # Consume ready CPU packets without waiting for the slowest cohort.
                for slot in list(waiting):
                    if not self.links[slot].poll():
                        continue
                    kind = waiting.pop(slot)
                    result = self.receive(slot)
                    episode = active[slot]
                    if kind == 'reset':
                        episode['obs'] = result
                    else:
                        action = episode.pop('submitted')
                        episode['transitions'].append(dict(
                            state=action['state'], chunk=action['chunk'],
                            h=action['h'], log_prob=action['log_prob'],
                            value=action['value'], reward=result['reward'],
                            k=result['k'], done=result['done']))
                        episode['max_stage'] = max(episode['max_stage'], result['max_stage'])
                        if result['done']:
                            episode.update(success=result['success'], controls=result['controls'])
                            done.append(episode)
                            del active[slot]
                            reset(slot)
                        else:
                            episode['obs'] = result
                    progressed = True

                if future is not None and future.done():
                    chunks, duration = future.result()
                    inference_seconds += duration
                    slots = in_flight
                    episodes = [active[s] for s in slots]
                    if chunks.shape != (len(slots), 50, 14) or not np.isfinite(chunks).all():
                        raise ValueError('pipeline VLA output shape/finite')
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
                        raise ValueError('pipeline requested horizon')
                    for i, slot in enumerate(slots):
                        episode = active[slot]
                        observation = episode.pop('obs')
                        episode['submitted'] = dict(
                            state=observation[self.policy_state_key], chunk=chunks[i],
                            h=hs[i], log_prob=logs[i], value=values[i])
                        self.links[slot].send(('chunk', chunks[i], hs[i], gamma))
                        waiting[slot] = 'chunk'
                    actor_seconds += time.monotonic()-tick
                    future, in_flight = None, None
                    progressed = True

                if future is None:
                    for group in groups:
                        slots = [s for s in group if s in active]
                        if not slots or any(s in waiting or 'obs' not in active[s] for s in slots):
                            continue
                        episodes = [active[s] for s in slots]
                        inputs = ([e['obs']['robot'] for e in episodes],
                                  [e['obs']['images'] for e in episodes],
                                  [e['seed'] for e in episodes],
                                  [len(e['transitions']) for e in episodes])
                        # MultiInference alone pads the final microbatch to8.
                        # Completed simulators do not produce repeated VLA requests.
                        future = executor.submit(predict, inputs)
                        in_flight = slots
                        requests += 1
                        actual_inputs += len(slots)
                        self.prepare_observations([e['obs'] for e in episodes])
                        progressed = True
                        break
                if not progressed:
                    tick = time.monotonic()
                    if waiting:
                        wait([self.links[s] for s in waiting], timeout=.002)
                    else:
                        time.sleep(.001)
                    idle_seconds += time.monotonic()-tick
            if len(done) != len(seeds) or {e['seed'] for e in done} != set(seeds):
                raise ValueError('pipeline incomplete/duplicate conditions')
            if any(not e['transitions'] or not e['transitions'][-1]['done'] for e in done):
                raise ValueError('pipeline unfinished episode')
            return done, dict(
                seconds=time.monotonic()-started, inference_seconds=inference_seconds,
                perception_seconds=self.perception_seconds-perception_before,
                actor_dispatch_seconds=actor_seconds, dispatcher_idle_seconds=idle_seconds,
                inference_requests=requests, actual_vla_inputs=actual_inputs,
                policy_copies=getattr(vla, 'copies', 1), simulators=len(self.links),
                cohort_width=width, pipeline_cohorts=len(groups), completed=len(done),
                inference_seconds_includes_perception=False, overlap_inference=True,
                observation='measured robot48 + RGB-estimated object26; no object truth across pipe',
                collector='causal_cohort_pipeline_v1', no_cross_round_prefetch=True)
        finally:
            executor.shutdown(wait=True)


class PipelinedNativePool(PipelineCollector, EstimatedNativePool):
    def __init__(self, vendor, workers, estimator_path, **kwargs):
        self.cohort_width = int(os.environ['IOTA_PIPELINE_WIDTH'])
        if self.cohort_width % 8 or workers % self.cohort_width:
            raise ValueError('native pipeline uses whole fixed-microbatch8 cohorts')
        kwargs['overlap_inference'] = False
        super().__init__(vendor, workers, estimator_path, **kwargs)
