"""Bind new visual campaigns to the verified immutable oracle inference entry."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


def make_inference(root, checkpoint, default):
    raw = os.environ.get('IOTA_PI_INFERENCE_BINDING')
    if not raw:
        return default(root, checkpoint)
    binding = json.loads(raw)
    if binding['mode'] != 'full_oracle_runtime_v1':
        raise ValueError('inference binding mode')
    release = binding['release']
    if not release or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in release):
        raise ValueError('inference binding release')
    source = Path(root)/'releases'/release/'src/iota_rl/insertion_pi05/runtime.py'
    if hashlib.sha256(source.read_bytes()).hexdigest() != binding['runtime_sha256']:
        raise ValueError('immutable inference source SHA')
    cp = Path(checkpoint)
    metadata = json.loads((cp/'manifest.json').read_text())
    if metadata['sha256'] != binding['checkpoint_sha256'] or not (cp/'state.msgpack').is_file() or (cp/'inference_export.json').exists():
        raise ValueError('bound full checkpoint identity')
    # Preserve the original defining module as well as its immutable source.
    name = 'iota_rl.insertion_pi05.runtime'
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    try:
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module.Inference(root, checkpoint)
    finally:
        if not binding.get('retain_canonical_module',False):
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
