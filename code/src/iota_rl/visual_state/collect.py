"""Render and label the SAME joint replay, atomically per episode, resumably."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import time
import numpy as np
from .data import CAMERAS, atomic_json, sha256
from iota_rl.state_act.environment import Insertion


def one(job):
    import h5py
    vendor, source, target, split, resolution = job
    source = Path(source); target = Path(target)
    if target.exists():
        with h5py.File(target, 'r') as f:
            if not bool(f.attrs['complete']) or f.attrs['source_sha256'] != sha256(source):
                raise ValueError('existing episode identity')
            return dict(seed=int(f.attrs['seed']), split=split, file=target.name,
                        success=bool(f.attrs['success']), sha256=sha256(target), reused=True,
                        bytes=target.stat().st_size)
    with np.load(source) as d:
        pose = d['pose'].copy(); actions = d['action'].copy(); seed = int(d['seed'])
        reference = d['state'].copy()
    if actions.shape != (400, 14): raise ValueError('source actions')
    started = time.monotonic(); env = Insertion(vendor, seed, pose)
    p = env.env.physics
    # Keep all400 expert controls, even after native success, for aligned VLA
    # training. The regular evaluation wrapper still terminates on success.
    temporary = target.with_suffix('.partial.hdf5')
    states = []; robot = []; stages = []; camera_positions = []; camera_rotations = []
    max_replay_error = 0.
    try:
        with h5py.File(temporary, 'w') as f:
            images = {c:f.create_dataset('rgb/'+c, (400, resolution, resolution, 3),
                dtype='u1', chunks=(1, resolution, resolution, 3), compression='gzip', compression_opts=1)
                for c in CAMERAS}
            camera_ids = [p.model.name2id(c, 'camera') for c in CAMERAS]
            for t, action in enumerate(actions):
                state = env.state.copy(); states.append(state)
                if t == 0 and np.max(np.abs(state-reference[t])) > 1e-5:
                    raise ValueError('initial-state replay mismatch')
                robot.append(env.ts.observation['qpos'].copy())
                camera_positions.append(p.data.cam_xpos[camera_ids].copy())
                camera_rotations.append(p.data.cam_xmat[camera_ids].copy())
                max_replay_error = max(max_replay_error, float(np.max(np.abs(state-reference[t]))))
                for c in CAMERAS:
                    images[c][t] = p.render(height=resolution, width=resolution, camera_id=c)
                if not np.array_equal(state, env.state): raise ValueError('render mutated physics')
                env.ts = env.env.step(action)
                stages.append(int(env.ts.reward))
            if len(states) != 400 or not np.isfinite(states).all(): raise ValueError('invalid replay')
            f.create_dataset('state', data=np.asarray(states, np.float32))
            f.create_dataset('robot', data=np.asarray(robot, np.float32))
            f.create_dataset('action', data=actions)
            f.create_dataset('stage_after_action', data=np.asarray(stages, np.int8))
            f.create_dataset('time', data=np.arange(400, dtype=np.float64)*.02)
            f.create_dataset('initial_pose', data=pose)
            # Fixed calibration can be used at deployment; no object labels.
            f.create_dataset('calibration/camera_names', data=np.asarray(CAMERAS, dtype='S32'))
            f.create_dataset('calibration/fovy', data=p.model.cam_fovy[camera_ids])
            f.create_dataset('calibration/camera_xpos', data=np.array(camera_positions))
            f.create_dataset('calibration/camera_xmat', data=np.array(camera_rotations))
            f.attrs.update(seed=seed, split=split, complete=True, paired_before_action=True,
                success=max(stages)==4, max_replay_state_error=max_replay_error,
                source_sha256=sha256(source), channel_order='RGB', control_dt=.02,
                timing='state/robot/RGB before action[t]; stage after action[t]',
                camera_extrinsics='per-frame world pose; wrists derive from measured robot kinematics')
            f.flush()
        temporary.replace(target)
    finally: env.close()
    return dict(seed=seed, split=split, file=target.name, success=max(stages)==4,
                sha256=sha256(target), seconds=time.monotonic()-started,
                bytes=target.stat().st_size, max_replay_state_error=max_replay_error)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--vendor', required=True)
    p.add_argument('--source', required=True); p.add_argument('--output', required=True)
    p.add_argument('--evidence', required=True); p.add_argument('--workers', type=int, default=8)
    p.add_argument('--resolution', type=int, default=224); p.add_argument('--limit', type=int)
    a = p.parse_args(); out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    evidence = Path(a.evidence); evidence.mkdir(parents=True, exist_ok=True)
    jobs = []
    for split in ('train', 'validation'):
        sources = sorted((Path(a.source)/split).glob('episode_*.npz'))
        if a.limit: sources = sources[:a.limit]
        jobs.extend((a.vendor, str(s), str(out/(split+'_'+s.stem+'.hdf5')), split, a.resolution) for s in sources)
    if not jobs: raise ValueError('empty replay source')
    import multiprocessing
    # The GPU owner invokes this module through runpy; submit the importable
    # module's function rather than a transient __main__ function to spawn.
    from iota_rl.visual_state.collect import one as worker
    rows = []; started = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context('spawn')) as ex:
        futures = [ex.submit(worker, job) for job in jobs]
        with (evidence/'episodes.jsonl').open('a') as log:
            for future in concurrent.futures.as_completed(futures):
                row = future.result(); rows.append(row); log.write(json.dumps(row)+'\n'); log.flush()
                status = dict(status='COLLECTING', completed=len(rows), total=len(jobs),
                    seconds=time.monotonic()-started, last=row)
                atomic_json(evidence/'status.json', status); print(json.dumps(status), flush=True)
    rows.sort(key=lambda r:(r['split'], r['seed']))
    manifest = dict(version=19, status='COMPLETE', cameras=CAMERAS, resolution=a.resolution,
        paired_before_action=True, state='current replay qpos30/qvel28/ctrl16',
        splits='source episode IDs; no cross-split frames', episodes=rows,
        seconds=time.monotonic()-started)
    atomic_json(out/'manifest.json', manifest); atomic_json(evidence/'COMPLETE.json', manifest)


if __name__ == '__main__': main()
