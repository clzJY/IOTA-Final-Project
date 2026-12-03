"""Logical frozen-policy replicas within a uniquely owned physical GPU set."""
import json
import os
from pathlib import Path

from .runtime import MultiInference


def replica_layout(owned, per_gpu):
    if not owned or len(set(owned)) != len(owned) or any(type(x) is not int or x < 0 for x in owned):
        raise ValueError('unique owned physical GPUs required')
    if type(per_gpu) is not int or per_gpu not in (1, 2):
        raise ValueError('one or two logical replicas per owned GPU')
    return list(owned)*per_gpu


class ReplicaView:
    """Non-owning prefix of an already gated replica bank for finite comparison."""
    def __init__(self, owner, count):
        if type(count) is not int or not 1 <= count <= owner.copies:
            raise ValueError('replica prefix outside owned bank')
        self.owner = owner
        self.copies, self.microbatch = count, owner.microbatch
        self.links, self.devices = owner.links[:count], owner.devices[:count]
        self.protocol, self.checkpoint_sha256, self.step = owner.protocol, owner.checkpoint_sha256, owner.step

    def receive(self, index):
        if not 0 <= index < self.copies:
            raise ValueError('replica view index')
        return self.owner.receive(index)

    def close(self):
        pass  # The outer owner alone closes every subprocess and pipe.


def serving(root, checkpoint):
    owned = json.loads(os.environ['IOTA_PI_POLICY_GPUS'])
    per_gpu = int(os.environ.get('IOTA_PI_REPLICAS_PER_GPU', '1'))
    layout = replica_layout(owned, per_gpu)
    vla = MultiInference(root, checkpoint, layout)
    record = os.environ.get('IOTA_REPLICA_LAYOUT_RECORD')
    if record:
        from iota_rl.visual_state.data import atomic_json
        atomic_json(Path(record), dict(owned_physical_gpus=owned,
            logical_replica_devices=layout, policy_copies=len(layout),
            replicas_per_gpu=per_gpu, fixed_microbatch=8))
    return vla
