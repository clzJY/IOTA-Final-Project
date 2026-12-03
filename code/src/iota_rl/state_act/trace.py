"""Lossless storage helper extracted unchanged from the accepted scale run."""
import os,hashlib
import numpy as np
def pack_rollouts(path, episodes, update_rng):
    """Lossless arrays, with offsets retaining each complete episode."""
    flat = [t for e in episodes for t in e['transitions']]
    offsets = np.r_[0, np.cumsum([len(e['transitions']) for e in episodes])]
    arrays = {k:np.asarray([t[k] for t in flat]) for k in
              ['state','chunk','h','k','reward','done','log_prob','value']}
    arrays.update(offsets=offsets, seeds=np.array([e['seed'] for e in episodes]),
        controls=np.array([e['controls'] for e in episodes]),
        success=np.array([e['success'] for e in episodes]),
        max_stage=np.array([e['max_stage'] for e in episodes]),
        pose=np.array([e['pose'] for e in episodes]), update_rng=update_rng.cpu().numpy())
    temp = path.with_suffix('.partial.npz'); np.savez_compressed(temp, **arrays); os.replace(temp,path)
    return hashlib.sha256(path.read_bytes()).hexdigest()
