"""Preloaded ACT training, explicit train split statistics and exact resume gate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from .model import StateACT, restore


def save(path, model, optimizer, generator, step, lineage):
    state = dict(config=model.config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                 generator=generator.get_state(), rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                 step=step, lineage=lineage)
    tmp = path.with_suffix('.partial.pt'); torch.save(state, tmp); os.replace(tmp, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(directory, device):
    start = time.monotonic(); episodes = []
    manifest = []
    for p in sorted(Path(directory).glob('episode_*.npz')):
        with np.load(p) as d:
            assert d['state'].shape == (400, 74) and d['action'].shape == (400, 14)
            assert np.max(d['stage']) == 4 and np.isfinite(d['state']).all() and np.isfinite(d['action']).all()
            episodes.append((d['state'].copy(), d['action'].copy()))
        manifest.append(dict(file=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    if len(episodes) < 4:
        raise RuntimeError('too few verified successful demonstrations')
    states = torch.as_tensor(np.stack([s for s, _ in episodes]), device=device)
    actions = torch.as_tensor(np.stack([a for _, a in episodes]), device=device)
    return states, actions, manifest, time.monotonic()-start


def batch(states, actions, generator, size, horizon):
    device = states.device
    eid = torch.randint(len(states), (size,), generator=generator, device=device)
    begin = torch.randint(400, (size,), generator=generator, device=device)
    index = begin[:, None]+torch.arange(horizon, device=device)
    return states[eid, begin], actions[eid[:, None], index.clamp_max(399)], index < 400


def main():
    p = argparse.ArgumentParser(); p.add_argument('--train', required=True); p.add_argument('--val', required=True)
    p.add_argument('--output', required=True); p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--seed', type=int, default=11); p.add_argument('--batch', type=int, default=128)
    p.add_argument('--gate-only', action='store_true'); p.add_argument('--resume')
    p.add_argument('--evidence'); p.add_argument('--checkpoint-every', type=int, default=1000)
    p.add_argument('--verify-resume', action='store_true')
    p.add_argument('--device', default='cuda'); a = p.parse_args()
    torch.set_num_threads(2); torch.manual_seed(a.seed); np.random.seed(a.seed)
    if a.device.startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    evidence = Path(a.evidence) if a.evidence else out
    evidence.mkdir(parents=True, exist_ok=True)
    if a.checkpoint_every < 1: raise ValueError('checkpoint cadence')
    states, actions, train_manifest, read_seconds = load_data(a.train, a.device)
    vs, va, val_manifest, val_read = load_data(a.val, a.device)
    assert not ({x['sha256'] for x in train_manifest} & {x['sha256'] for x in val_manifest})
    lineage = dict(train=train_manifest, validation=val_manifest, preload_seconds=read_seconds,
                   validation_preload_seconds=val_read, preloaded_bytes=(states.numel()+actions.numel())*4,
                   input='current simulator state74; no images or phase labels', seed=a.seed,
                   steps=a.steps, batch=a.batch, optimizer='AdamW lr1e-4 weight_decay1e-4', kl_weight=10)
    if a.resume: lineage['parent_sha256'] = hashlib.sha256(Path(a.resume).read_bytes()).hexdigest()
    model = StateACT().to(a.device)
    model.set_normalization(states.flatten(0, 1), actions.flatten(0, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    generator = torch.Generator(device=a.device).manual_seed(a.seed+17)
    start_step = 0
    if a.resume:
        model, cp = restore(a.resume, a.device)
        assert cp['lineage']['train'] == train_manifest and cp['lineage']['validation'] == val_manifest
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        optimizer.load_state_dict(cp['optimizer']); generator.set_state(cp['generator'].cpu())
        torch.set_rng_state(cp['rng'].cpu())
        if cp['cuda_rng']: torch.cuda.set_rng_state_all([x.cpu() for x in cp['cuda_rng']])
        start_step = cp['step']
    def update():
        model.train(); optimizer.zero_grad(set_to_none=True)
        loss, rec, kl = model.loss(*batch(states, actions, generator, a.batch, model.horizon))
        if not torch.isfinite(loss): raise RuntimeError('nonfinite ACT loss')
        loss.backward(); norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        if not torch.isfinite(norm): raise RuntimeError('nonfinite ACT gradient')
        optimizer.step()
        return float(loss), float(rec), float(kl), float(norm)
    if a.resume and a.verify_resume:
        save(out/'resume_finite_before.pt', model, optimizer, generator, start_step, lineage)
        expected = update(); reference = {k:v.clone()for k,v in model.state_dict().items()}
        model, cp = restore(out/'resume_finite_before.pt', a.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        optimizer.load_state_dict(cp['optimizer']); generator.set_state(cp['generator'].cpu())
        torch.set_rng_state(cp['rng'].cpu())
        if cp['cuda_rng']: torch.cuda.set_rng_state_all([x.cpu() for x in cp['cuda_rng']])
        actual = update(); difference = max(float((v-reference[k]).abs().max())for k,v in model.state_dict().items())
        if difference > 1e-6 or abs(expected[0]-actual[0]) > 1e-6: raise RuntimeError('base ACT resume mismatch')
        start_step += 1
        (evidence/'resume_gate.json').write_text(json.dumps(dict(status='PASS',next_update_parameter_max_abs=difference,step=start_step),indent=2))
    # First validate actual optimizer/RNG restore by comparing the next update.
    if start_step == 0:
        losses = [update() for _ in range(8)]
        save(out/'finite_restore.pt', model, optimizer, generator, 8, lineage)
        expected = update(); expected_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model, cp = restore(out/'finite_restore.pt', a.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        optimizer.load_state_dict(cp['optimizer']); generator.set_state(cp['generator'].cpu())
        torch.set_rng_state(cp['rng'].cpu())
        if cp['cuda_rng']: torch.cuda.set_rng_state_all([x.cpu() for x in cp['cuda_rng']])
        actual = update()
        diff = max(float((v-expected_state[k]).abs().max()) for k, v in model.state_dict().items())
        if diff > 1e-6 or abs(actual[0]-expected[0]) > 1e-6:
            raise RuntimeError(f'ACT next-update restore mismatch {diff}')
        start_step = 9
        gate = dict(status='PASS', next_update_parameter_max_abs=diff, finite_updates=9,
                    parameters=sum(p.numel() for p in model.parameters()), preload_seconds=read_seconds,
                    train_episodes=len(states), validation_episodes=len(vs), losses=losses)
        (evidence/'finite_gate.json').write_text(json.dumps(gate, indent=2)); print(json.dumps(gate), flush=True)
        save(out/'gate_last.pt', model, optimizer, generator, 9, lineage)
        if a.gate_only: return
    started = time.monotonic(); previous = started
    with (evidence/'metrics.jsonl').open('a') as log:
        for step in range(start_step+1, a.steps+1):
            result = update()
            if step % 100 == 0:
                if a.device.startswith('cuda'): torch.cuda.synchronize()
                elapsed = time.monotonic()-previous; previous = time.monotonic()
                with torch.no_grad():
                    model.eval(); sb, ab, vb = batch(vs, va, generator, a.batch, model.horizon)
                    pred = model.normalize_action(model.predict(sb))
                    err = (pred-model.normalize_action(ab)).abs().mean(-1)
                    validation = float((err*vb).sum()/vb.sum())
                row = dict(step=step, loss=result[0], reconstruction=result[1], kl=result[2],
                           gradient_norm=result[3], prior_validation_L1=validation,
                           seconds_per_100=elapsed, total_seconds=time.monotonic()-started)
                log.write(json.dumps(row)+'\n'); log.flush(); print(json.dumps(row), flush=True)
            if step % a.checkpoint_every == 0 or step == a.steps:
                sha = save(out/f'step_{step:06d}.pt', model, optimizer, generator, step, lineage)
                (out/'latest.json').write_text(json.dumps(dict(step=step, sha256=sha,
                    checkpoint=str(out/f'step_{step:06d}.pt')), indent=2))
    (out/'COMPLETE.json').write_text(json.dumps(dict(step=a.steps, checkpoint=str(out/f'step_{a.steps:06d}.pt'),
                                                     sha256=sha, seconds=time.monotonic()-started), indent=2))


if __name__ == '__main__': main()
