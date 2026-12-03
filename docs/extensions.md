# Visual-state and VLA extensions

The actual implemented sources are in `code/src/iota_rl/visual_state` and `insertion_pi05`, including synchronized collection, supervised perception, causal sensor workers, sparse-reward horizon PPO, and independent inference replicas. Legacy cluster launchers are under `code/reference/cluster/`; they contain ownership and placement checks and are not portable one-command launchers. No SSH credentials, queues, host registry or controller state are distributed.

## Vision

Install `pip install torchvision==0.22.1 Pillow`; use `python -m iota_rl.visual_state.collect --help` and `python -m iota_rl.visual_state.train --help` for collection/training options. Train on synchronized pre-action RGB/object labels. The two-frame model uses adjacent native control frames, not arbitrary previous replanning boundaries. Runtime concatenates measured robot48 with predicted object26. Labels never enter estimator forward() or visual worker messages.

From code/, after obtaining the matching base and estimator:

```bash
python scripts/estimated_act.py --job campaign --estimator checkpoints/pose_f2.pt --checkpoint checkpoints/base_ACT_10k.pt --vendor vendor/act_state_env --output runs/visual11 --evidence records/visual11 --seed 11 --iterations 2000 --episodes 64 --workers 16
```

The portable campaign uses the documented nonoverlapping condition schedule. Its trace layout differs from the archived cluster campaigns. It reproduces the recipe, not bitwise old physics.

## Native pi0.5 runtime

The original modified OpenPI source plus our joint hybrid adapter are included in `code/vendor/pi05_native` with upstream licenses. Checkpoints/tokenizer are requested separately, not downloaded by imports. Set the following from the repository root:

```bash
export PYTHONPATH="$PWD/code/src:$PWD/code/vendor/pi05_native/src:$PWD/code/vendor/pi05_native/vendor/legacy_pi05_v1/openpi_src:$PYTHONPATH"
python -m iota_rl.insertion_pi05.horizon --help
```

OpenPI requires a separate compatible JAX/Flax environment; see requirements-vla.txt. Do not replace it with a floating latest OpenPI and expect identical checkpoint graphs. The archived training script documents data, hybrid trainability, global batch32 and 20k training; its hostname/device checks must be configured deliberately for a new machine. Source suffices to inspect the implemented method, but a full VLA run requires author-supplied asset protocol and a provisioned CUDA environment. CPU smoke tests do not validate a heavyweight VLA forward pass.

For relocation, export `IOTA_PI05_ASSET_MAP=/absolute/path/asset_map.json`, a JSON dictionary from each original `protocol.json` cfg source/base/tokenizer path to the local counterpart. Map source to code/vendor/pi05_native. Keep the original protocol/checkpoint manifests unchanged. Do not set IOTA_PI05_CANONICAL_INFERENCE to a private server path; default inference uses the distributed implementation. Original campaigns used stricter reference-prediction numerical gates before hardware moves.

The tests include actual-k returns, causal frame alignment, measured/estimated state separation, sensor rejection of object truth, and independent seed streams. Full score reproduction is intentionally separate from dependency-light result verification.
