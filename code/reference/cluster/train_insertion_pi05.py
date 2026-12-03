#!/usr/bin/env python3
"""Fixed-H50 standard hybrid pi05 insertion, finite gates then fresh20k run."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time


def main():
    p = argparse.ArgumentParser(); p.add_argument('--config', required=True)
    p.add_argument('--gate-only', action='store_true'); p.add_argument('--resume')
    a = p.parse_args(); cfg = json.loads(Path(a.config).read_text())
    if socket.gethostname() != cfg['hostname']: raise ValueError('hostname')
    root = Path(cfg['root']); out = root/cfg['output']; ev = root/cfg['evidence']
    out.mkdir(parents=True, exist_ok=True); ev.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/'src')]
    from iota_rl.visual_state.data import atomic_json, sha256, PROMPT
    def status(phase, **kw):
        atomic_json(ev/'status.json', dict(status=phase, pid=os.getpid(), hostname=socket.gethostname(),
            updated_at=time.time(), **kw))
    import subprocess
    locks = []
    for gpu, uuid in zip(cfg['gpus'], cfg['gpu_uuids']):
        if subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=uuid','--format=csv,noheader'], text=True).strip() != uuid:
            raise ValueError('GPU UUID')
        lock = (root/'.locks'/f'{uuid}.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB); locks.append(lock)
        import xml.etree.ElementTree as ET
        xml = ET.fromstring(subprocess.check_output(['nvidia-smi','-q','-x',f'--id={gpu}'], text=True))
        if xml.findall('.//process_info'): raise ValueError('GPU compute/graphics owner')
    os.environ.update(CUDA_VISIBLE_DEVICES=','.join(map(str,cfg['gpus'])),
        XLA_PYTHON_CLIENT_PREALLOCATE='false', JAX_PLATFORMS='cuda', OMP_NUM_THREADS='6',
        OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        OPENPI_DATA_HOME=cfg['tokenizer'], JAX_COMPILATION_CACHE_DIR=str(out/'jax_cache'))
    sys.path[:0] = [str(root/'cache/openpi-client-012'), str(Path(cfg['source'])/'src'),
                   str(Path(cfg['source'])/'vendor/legacy_pi05_v1/openpi_src')]
    import jax
    import numpy as np
    from flax import serialization
    from openpi.models import gemma
    from openpi.models.tokenizer import PaligemmaTokenizer
    from hanging_mug_research.joint_model import load_base, JointEngine
    from iota_rl.insertion_pi05.data import InsertionDataset
    if len(jax.local_devices()) != len(cfg['gpus']): raise ValueError('device count')
    original_remat = gemma.nn.remat
    def remat(target, *args, **kwargs):
        if target is gemma.Block: kwargs['policy'] = jax.checkpoint_policies.dots_with_no_batch_dims_saveable
        return original_remat(target, *args, **kwargs)
    gemma.nn.remat = remat
    recipe = cfg['recipe']
    if recipe['global_batch'] != recipe['devices']*recipe['accumulation']*recipe['microbatch_per_device']:
        raise ValueError('global32')
    status('VERIFYING_BASE')
    # The already accepted base manifest binds every pretrained tensor file.
    reference = json.loads(Path(cfg['base_reference_protocol']).read_text())
    for row in reference['model']['files']:
        path = Path(cfg['base'])/'params'/row['path']
        if path.stat().st_size != row['size'] or sha256(path) != row['sha256']:
            raise ValueError('base parameter identity: '+row['path'])
    status('PRELOADING_SYNCHRONIZED_RGB')
    began = time.monotonic(); dataset = InsertionDataset(cfg['data'])
    val = InsertionDataset(cfg['data'], 'validation', dataset.statistics, preload=False)
    if set(dataset.data.ids)&set(val.data.ids): raise ValueError('split leakage')
    tokenizer = PaligemmaTokenizer(max_len=200)
    from openpi.policies.aloha_policy import AlohaInputs
    raw = dataset.data
    # Independent public-transform check and full14-dimensional inverse check.
    official = AlohaInputs(adapt_to_pi=True)(dict(state=raw.robot[0, 0].copy(),
        actions=raw.actions[0, :50].copy(), images={
            name:raw.rgb(0, 0)[i].transpose(2,0,1) for i,name in enumerate(['cam_high','cam_left_wrist','cam_right_wrist'])}))
    np.testing.assert_allclose(dataset.encoded_states[0,0], official['state'], atol=1e-6)
    np.testing.assert_allclose(dataset.encoded_actions[0,:50], official['actions'], atol=1e-6)
    roundtrip = dataset.decode(dataset.normalize(dataset.encoded_actions[0,:50], 'action'))
    np.testing.assert_allclose(roundtrip, raw.actions[0,:50], atol=1e-5)
    protocol = dict(version=19, cfg=cfg, dataset_sha256=sha256(Path(cfg['data'])/'manifest.json'),
        normalization=dataset.statistics, fixed_prompt=PROMPT,
        fixed_prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(), action='ALOHA sim absolute14; native adapt_to_pi true; model32 zero pad',
        input='RGB three cameras + robot14 only; no object state or stages',
        supervision='all real starts of successful training replays; repeat-last H50',
        original_base_files=reference['model']['files'])
    if a.resume and json.loads((out/'protocol.json').read_text()) != protocol: raise ValueError('resume protocol')
    atomic_json(out/'protocol.json', protocol)
    atomic_json(ev/'loader.json', dict(seconds=time.monotonic()-began, preloaded_bytes=raw.preloaded_bytes,
        train_episodes=len(raw.rows), validation_episodes=len(val.data.rows), public_adapter_exact=True,
        inverse_max_error=float(np.max(np.abs(roundtrip-raw.actions[0,:50])))))
    status('LOADING_PI05_BASE')
    _, model, report = load_base(Path(cfg['base']), 42, mode='hybrid')
    if sum(v['parameters'] for k,v in report.items() if k!='frozen') != 485836832: raise ValueError('trainability')
    engine = JointEngine(model, recipe); del model
    def batch(step): return dataset.batch(tokenizer, 42, step, 32, recipe['devices'], recipe['accumulation'], recipe['microbatch_per_device'])
    def exact(x, y):
        for left,right in zip(x['leaves'], y['leaves'], strict=True): np.testing.assert_array_equal(left,right)
    def save(step, gate=False):
        folder = out/('gates' if gate else 'checkpoints'); folder.mkdir(exist_ok=True)
        target = folder/f'step_{step:08d}'; temp = folder/f'.step_{step:08d}.partial'
        if target.exists() or temp.exists(): raise FileExistsError('checkpoint collision')
        temp.mkdir(); payload = serialization.msgpack_serialize(engine.snapshot())
        digest = hashlib.sha256(payload).hexdigest()
        with (temp/'state.msgpack').open('wb') as f: f.write(payload); f.flush(); os.fsync(f.fileno())
        del payload
        atomic_json(temp/'manifest.json', dict(step=step, sha256=digest, protocol_sha256=sha256(out/'protocol.json')))
        temp.rename(target)
        if sha256(target/'state.msgpack') != digest: raise ValueError('saved checkpoint SHA')
        if not gate: atomic_json(out/'latest.json', dict(step=step, path=str(target), sha256=digest))
        return target
    def restore(path):
        path = Path(path); meta = json.loads((path/'manifest.json').read_text())
        if meta['protocol_sha256'] != sha256(out/'protocol.json') or sha256(path/'state.msgpack') != meta['sha256']:
            raise ValueError('checkpoint identity')
        engine.restore(serialization.msgpack_restore((path/'state.msgpack').read_bytes()))
        if int(engine.host_state().step) != meta['step']: raise ValueError('optimizer step')
    if a.resume:
        restore(a.resume)
    else:
        status('FINITE_OPTIMIZER_SAVE_RESTORE')
        initial = engine.snapshot(); timings = []
        for i in range(4):
            obs, actions = batch(i); t = time.monotonic(); values,norm,finite = engine.step(obs, actions)
            if not bool(finite) or not float(norm)>0: raise ValueError('nonfinite/zero gradient')
            timings.append(time.monotonic()-t)
        cp = save(4, gate=True); before = engine.snapshot(); obs,actions = batch(4)
        engine.step(obs,actions); expected = engine.snapshot(); restore(cp); exact(before,engine.snapshot())
        engine.step(obs,actions); exact(expected, engine.snapshot()); del before,expected
        for leaf in jax.tree.leaves(engine.state.params):
            host = np.asarray(leaf)
            for rank in range(1, len(engine.devices)): np.testing.assert_array_equal(host[0], host[rank])
        from flax import nnx
        infer = jax.jit(lambda params, frozen, key, obs:
            nnx.merge(engine.graph, params, frozen).sample_actions(key, obs, num_steps=10))
        raw_images = {name:raw.rgb(0, 0)[i] for i,name in enumerate(['top','left_wrist','right_wrist'])}
        native_obs = dataset.sensor_observation(raw.robot[0,0], raw_images, tokenizer)
        prediction = np.asarray(infer(engine.host_state().params, engine.frozen, jax.random.key(88), native_obs))
        if prediction.shape != (1,50,32) or not np.isfinite(dataset.decode(prediction[0])).all():
            raise ValueError('finite native sensor inference')
        atomic_json(ev/'acceptance.json', dict(status='PASS', next_update_restore_exact=True, all_replicas_equal=True,
            finite_update_seconds=timings, global_batch=32, trainable=report, formal_updates=0,
            sensor_inference_shape=list(prediction.shape)))
        engine.restore(initial); del initial
        if int(engine.host_state().step) != 0: raise ValueError('fresh formal optimizer')
        if a.gate_only: status('COMPLETE_FINITE_GATE'); return
    stop = [False]
    for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, lambda *_:stop.__setitem__(0,True))
    start = int(engine.host_state().step); durations = []
    status('FORMAL_TRAINING', step=start, target=recipe['optimizer_steps'])
    with concurrent.futures.ThreadPoolExecutor(1) as pool, (ev/'updates.jsonl').open('a') as log:
        pending = pool.submit(batch, start)
        for step in range(start, recipe['optimizer_steps']):
            obs,actions = pending.result()
            if step+1 < recipe['optimizer_steps']: pending = pool.submit(batch, step+1)
            t = time.monotonic(); values,norm,finite = engine.step(obs,actions); durations.append(time.monotonic()-t)
            if not bool(finite) or not float(norm)>0: raise ValueError('formal finite gradient')
            row = dict(step=step+1, loss=float(values[0]), gradient_norm=float(norm), update_seconds=durations[-1])
            log.write(json.dumps(row)+'\n'); log.flush()
            if (step+1)%20 == 0: status('FORMAL_TRAINING', step=step+1, target=recipe['optimizer_steps'],
                mature_seconds=float(np.mean(durations[-100:])), last=row)
            if (step+1)%5000 == 0 or stop[0]:
                status('SAVING_CHECKPOINT', step=step+1); path = save(step+1)
                status('FORMAL_TRAINING', step=step+1, target=recipe['optimizer_steps'], checkpoint=str(path))
            if stop[0]: status('STOPPED_WITH_CHECKPOINT', step=step+1); return
    atomic_json(ev/'COMPLETE.json', dict(step=recipe['optimizer_steps'], checkpoint=str(path)))
    status('COMPLETE', step=recipe['optimizer_steps'])


if __name__ == '__main__': main()
