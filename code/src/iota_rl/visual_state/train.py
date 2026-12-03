"""Deterministic episode-split pose training, real next-update resume gate."""
import argparse
import copy
import json
import os
from pathlib import Path
import signal
import time
import numpy as np
import torch
from .data import Episodes, OBJECT_INDEX, atomic_json, sha256
from .model import ObjectStateEstimator


def samples(dataset, seed, step, size, frames, device):
    episodes, starts = dataset.sample(seed, step, size)
    images = np.stack([np.stack([dataset.rgb(e, max(0, int(t)-j))
        for j in reversed(range(frames))]) for e, t in zip(episodes, starts)])
    targets = dataset.states[episodes, starts][:, OBJECT_INDEX]
    return torch.as_tensor(images, device=device), torch.as_tensor(targets, device=device)


def metrics(model, dataset, frames, device):
    errors = []; rotations = []; velocities = []
    model.eval()
    with torch.no_grad():
        for i in range(16):
            images, targets = samples(dataset, 191919, i, 32, frames, device)
            predicted = model.predict(images)
            for p in (slice(0, 3), slice(7, 10)):
                errors.extend(torch.linalg.vector_norm(predicted[:, p]-targets[:, p], dim=-1).cpu().tolist())
            for q in (slice(3, 7), slice(10, 14)):
                cosine = (predicted[:, q]*targets[:, q]).sum(-1).abs().clamp(0, 1)
                rotations.extend((2*torch.acos(cosine)*180/np.pi).cpu().tolist())
            velocities.extend((predicted[:, 14:]-targets[:, 14:]).abs().mean(-1).cpu().tolist())
    return dict(position_mean_mm=float(np.mean(errors)*1000), position_p95_mm=float(np.percentile(errors, 95)*1000),
        orientation_mean_deg=float(np.mean(rotations)), orientation_p95_deg=float(np.percentile(rotations, 95)),
        velocity_mae_mixed_linear_angular=float(np.mean(velocities)), frames=512,
        caveat='frame-sampled validation, not task success or occlusion-specific tail')


def main():
    p = argparse.ArgumentParser(); p.add_argument('--data', required=True)
    p.add_argument('--output', required=True); p.add_argument('--evidence', required=True)
    p.add_argument('--pretrained', required=True); p.add_argument('--frames', type=int, choices=[1, 2], default=2)
    p.add_argument('--steps', type=int, default=10000); p.add_argument('--batch', type=int, default=64)
    p.add_argument('--seed', type=int, default=11); p.add_argument('--gate-only', action='store_true')
    p.add_argument('--resume'); a = p.parse_args()
    torch.set_num_threads(4); torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True; device = 'cuda'
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    evidence = Path(a.evidence); evidence.mkdir(parents=True, exist_ok=True)
    stop = [False]
    for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, lambda *_:stop.__setitem__(0, True))
    atomic_json(evidence/'status.json', dict(status='LOADING_DATA', pid=os.getpid()))
    started = time.monotonic()
    train = Episodes(a.data, 'train', ['top', 'angle'])
    val = Episodes(a.data, 'validation', ['top', 'angle'])
    if set(train.ids)&set(val.ids): raise ValueError('episode split leakage')
    model = ObjectStateEstimator(a.frames, 2, a.pretrained).to(device)
    target = torch.as_tensor(train.states[..., OBJECT_INDEX].reshape(-1, 26), device=device)
    model.mean.copy_(target.mean(0)); model.scale.copy_(target.std(0, unbiased=False).clamp_min(.01)); del target
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    lineage = dict(dataset_sha256=sha256(Path(a.data)/'manifest.json'), pretrained_sha256=sha256(a.pretrained),
        train_ids=train.ids.tolist(), val_ids=val.ids.tolist(), frames=a.frames, cameras=['top', 'angle'],
        steps=a.steps, batch=a.batch, seed=a.seed, velocity='current supervised velocities; history at native0.02s',
        architecture='ResNet18+spatial softargmax+regression; not PoseCNN reproduction')
    atomic_json(out/'protocol.json', lineage)
    def save(step, name):
        path = out/name; temp = path.with_suffix('.partial.pt')
        torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), step=step, lineage=lineage,
            rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), temp)
        os.replace(temp, path); return path
    def restore(path):
        cp = torch.load(path, weights_only=False, map_location=device)
        if cp['lineage'] != lineage: raise ValueError('restore lineage')
        model.load_state_dict(cp['model']); opt.load_state_dict(cp['optimizer'])
        torch.set_rng_state(cp['rng'].cpu()); torch.cuda.set_rng_state_all([x.cpu() for x in cp['cuda_rng']])
        return cp['step']
    def update(step):
        model.train(); opt.zero_grad(set_to_none=True)
        images, targets = samples(train, a.seed, step, a.batch, a.frames, device)
        with torch.autocast('cuda', dtype=torch.bfloat16): loss = model.loss(images, targets)
        loss.backward(); norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        if not torch.isfinite(loss) or not torch.isfinite(norm): raise ValueError('nonfinite pose update')
        opt.step(); return float(loss), float(norm)
    start = restore(a.resume) if a.resume else 0
    if not a.resume:
        # Gate updates are discarded; formal training starts from saved step0.
        origin = save(0, 'initial.pt'); before = update(0); gate = save(1, 'gate.pt')
        update(1); expected = {k:v.clone() for k, v in model.state_dict().items()}
        restore(gate); update(1)
        diff = max(float((v-expected[k]).abs().max()) for k,v in model.state_dict().items())
        if diff > 1e-6: raise ValueError('pose next-update restore mismatch')
        model.eval(); images, _ = samples(val, a.seed, 0, 4, a.frames, device)
        with torch.no_grad():
            original = model.predict(images)
            changed = model.predict(torch.zeros_like(images))
        sensitivity = float((original-changed).abs().max())
        if sensitivity <= 1e-8: raise ValueError('pose estimator ignores RGB')
        atomic_json(evidence/'acceptance.json', dict(status='PASS', next_update_max_diff=diff,
            RGB_perturbation_max_change=sensitivity, first_loss=before[0], gradient_norm=before[1]))
        restore(origin)
        if a.gate_only:
            atomic_json(evidence/'COMPLETE.json', dict(status='FINITE_GATE_PASS')); return
    times = []
    with (evidence/'updates.jsonl').open('a') as log:
        for step in range(start, a.steps):
            began = time.monotonic(); loss, norm = update(step); times.append(time.monotonic()-began)
            if (step+1)%20 == 0:
                row = dict(step=step+1, loss=loss, gradient_norm=norm, seconds=times[-1]); log.write(json.dumps(row)+'\n'); log.flush()
                atomic_json(evidence/'status.json', dict(status='TRAINING', pid=os.getpid(), step=step+1,
                    target=a.steps, mature_seconds=float(np.mean(times[-100:])), preload_seconds=began-started-sum(times[:-1]),
                    preloaded_bytes=train.preloaded_bytes+val.preloaded_bytes))
            if (step+1)%500 == 0:
                atomic_json(evidence/f'validation_{step+1:06d}.json', metrics(model, val, a.frames, device))
            if (step+1)%1000 == 0 or step+1 == a.steps or stop[0]:
                path = save(step+1, f'step_{step+1:06d}.pt')
                atomic_json(out/'latest.json', dict(step=step+1, path=str(path), sha256=sha256(path)))
            if stop[0]:
                atomic_json(evidence/'status.json', dict(status='STOPPED_WITH_CHECKPOINT', step=step+1)); return
    atomic_json(evidence/'COMPLETE.json', dict(status='COMPLETE', step=a.steps,
        checkpoint=str(path), sha256=sha256(path), validation=metrics(model, val, a.frames, device)))


if __name__ == '__main__': main()
