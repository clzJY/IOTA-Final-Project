"""Explicit sensor/label separation for synchronized insertion observations."""
from pathlib import Path
import hashlib
import json
import numpy as np

CAMERAS = ('top', 'left_wrist', 'right_wrist', 'angle')
OBJECT_INDEX = np.r_[16:30, 46:58]
ROBOT_INDEX = np.r_[0:16, 30:46, 58:74]
PROMPT = 'Insert the red peg into the blue socket using both arms.'


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial.json')
    tmp.write_text(json.dumps(value, indent=2)); tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()


def assemble_state(robot_state, predicted_objects):
    """No object label may be supplied in robot_state; exactly48 measured values."""
    robot_state = np.asarray(robot_state); predicted_objects = np.asarray(predicted_objects)
    if robot_state.shape[-1] != 48 or predicted_objects.shape[-1] != 26:
        raise ValueError('explicit48 measured +26 estimated boundary')
    result = np.empty((*robot_state.shape[:-1], 74), dtype=np.float32)
    result[..., ROBOT_INDEX] = robot_state; result[..., OBJECT_INDEX] = predicted_objects
    for s in (slice(19, 23), slice(26, 30)):
        q = result[..., s]; n = np.linalg.norm(q, axis=-1, keepdims=True)
        if (n < 1e-7).any(): raise ValueError('invalid estimated quaternion')
        result[..., s] = q/n
    if not np.isfinite(result).all(): raise ValueError('invalid assembled observation')
    return result


class Episodes:
    """Read sealed episode identities; optionally preload selected RGB views once."""
    def __init__(self, root, split, cameras, preload=True, require_success=False):
        import h5py
        self.root = Path(root); self.cameras = tuple(cameras)
        doc = json.loads((self.root/'manifest.json').read_text())
        if doc['status'] != 'COMPLETE': raise ValueError('unsealed dataset')
        self.rows = [r for r in doc['episodes'] if r['split'] == split and (r['success'] or not require_success)]
        if not self.rows: raise ValueError('empty episode split')
        self.states = []; self.actions = []; self.images = []; self.robot = []; self.ids = []
        self.paths = []; self.preloaded_bytes = 0
        for row in self.rows:
            p = self.root/row['file']; self.paths.append(p)
            if sha256(p) != row['sha256']: raise ValueError('episode checksum')
            with h5py.File(p, 'r') as f:
                if not bool(f.attrs['paired_before_action']) or f['state'].shape != (400, 74):
                    raise ValueError('pairing/schema')
                self.states.append(f['state'][:]); self.actions.append(f['action'][:])
                self.robot.append(f['robot'][:]); self.ids.append(int(f.attrs['seed']))
                if preload:
                    rgb = np.stack([f['rgb/'+c][:] for c in self.cameras], axis=1)
                    self.preloaded_bytes += rgb.nbytes; self.images.append(rgb)
        self.states = np.stack(self.states); self.actions = np.stack(self.actions)
        self.robot = np.stack(self.robot); self.ids = np.array(self.ids)
        # Avoid a second full RGB copy in np.stack: retain per-episode arrays.
        self.preload = preload

    def rgb(self, episode, time):
        if self.preload: return self.images[int(episode)][int(time)]
        import h5py
        with h5py.File(self.paths[int(episode)], 'r') as f:
            return np.stack([f['rgb/'+c][int(time)] for c in self.cameras])

    def sample(self, seed, step, size):
        rng = np.random.default_rng(np.random.SeedSequence([seed, step]))
        return rng.integers(len(self.rows), size=size), rng.integers(400, size=size)
