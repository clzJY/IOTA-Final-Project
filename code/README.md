# Reproduce the frozen state-ACT execution-horizon experiment

This is the IOTA5201 reproduce-and-extend course implementation. The action generator is a small state-conditioned ACT variant. PPO updates only the execution-horizon actor and critic. This is an independent method-level reproduction of DEHP on a substituted ACT task, not numerical replication of the ACT or DEHP benchmarks.

## 1. Setup

Measured environment: Python3.11.13; PyTorch2.7.1+cu126; MuJoCo2.3.7; dm_control1.0.14; pyquaternion0.9.9. One GPU per independent run; no DDP. Small changes in floating point or simulator/runtime versions can change closed-loop contacts and success counts.

From this `code/` directory, create your own environment and install:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
```

Use the PyTorch wheel appropriate for your CUDA installation. Select a GPU externally if running outside Slurm; within Slurm use the allocated CUDA device. The vendor assets and MIT license are included; no separate ACT installation or image dataset is required.

## 2. Check the reported outcomes without training

```bash
python scripts/verify_results.py
python -m unittest discover -s tests -v
```

The first command uses the standard library and checks all9600 supplied milestone-development rows. The second requires PyTorch and checks SMDP durations, two-hot values, frozen-base gradients, restore/trace contracts and nonoverlapping reset streams. It does not train a new scientific run.

After requesting the matching inference assets from @clzJY and placing them under `checkpoints/`, run:

```bash
python scripts/evaluate_head.py --seed 11 --output runs/recheck_seed11 --workers 16
```

Repeat with seeds23/37 and separate outputs. Reported evaluation used16simulators, stochastic categorical PPO (not argmax), and the same100 reset IDs500000–500099. Asset hashes link back to the original full training checkpoints. These stripped files omit optimizer states and cannot be used to resume training.

## 3. Generate the state demonstration dataset

```bash
python -m iota_rl.state_act.collect --vendor vendor/act_state_env --output data/train --seed-start 100000 --attempts 1000 --workers 12 --evidence records/collection_train
python -m iota_rl.state_act.collect --vendor vendor/act_state_env --output data/validation --seed-start 200000 --attempts 100 --workers 12 --evidence records/collection_validation
```

Our pinned run retained969successful training and98validation trajectories, each400steps. The script logs every attempted reset and keeps only native stage4 successful demonstrations. If your count differs, document it rather than calling it the same dataset. States are captured in the joint-control replay immediately before the action. Failed-attempt metadata is retained. No image arrays are generated.

## 4. Pretrain the shared base ACT

```bash
python -m iota_rl.state_act.train --train data/train --val data/validation --output runs/base_seed11 --evidence records/base_seed11 --seed 11 --steps 10000 --batch 128
```

Global batch128, H32, AdamW lr1e-4/weight_decay1e-4, normalized L1+10KL. The trainer performs a finite-update save/restore replay before continuing. Use the final10k checkpoint for every main length experiment. Never substitute a30k/50k base into the existing comparison.

## 5. Train the horizon PPO

```bash
python -m iota_rl.state_act.campaign --checkpoint runs/base_seed11/step_010000.pt --vendor vendor/act_state_env --output runs/PPO_seed11 --evidence records/PPO_seed11 --seed 11 --iterations 2000 --episodes 64 --workers 16
```

Repeat for seeds23/37, sharing the frozen base. Independent runs may use separate GPUs; they never synchronize gradients. Defaults are gamma.9947, lambda.99, clip.05,5epochs, minibatch2048, actor Adam1e-4 and critic Adam1e-3. Critic warmup uses128uniform-horizon episodes and20epochs. Engineering PPO updates are discarded before the formal uniform head is initialized and warmed again. Only sparse terminal success is rewarded; no call penalty or action-error proxy is used.

This portable campaign preserves the mathematical implementation and the published stage1/continuation reset schedule. It saves compressed complete rollouts and periodic full optimizer/RNG checkpoints. It automatically evaluates at200/500/1000/2000rounds using a separate16simulator pool. Resume it only from its own checkpoint with the same arguments plus `--resume <checkpoint>`; it deliberately rejects the archival cluster run's different lineage. Use unique output/evidence directories for independent reruns.

The archived original `reference/campaign.py` trained the initial200rounds, and `reference/scale.py` continued the original three accepted parents on the cluster. They are retained verbatim for provenance, not portable cluster launchers. Original topology was16simulators for the first200rounds, then32/64/32 for the three continuations. The portable command uses the requested pool throughout; exact bitwise reproduction of the recorded run is not promised. `src/.../scale.py` is the archived implementation and should not be used as the portable entry point.

Do not simply extend the old400000stream formula to2000rounds: it would overlap other seeds and development conditions. `schedule.py` explicitly switches after round200 to1,000,000/1,200,000/1,400,000. The700000–700199 final test remains unopened and is not an automatic stage.

## 6. Optional base convergence experiment

The independent base curves in the report use the same969/98dataset, seeds11/23/37, batch128, and10k/30k/50k checkpoints. For seed11 continue its10k model with full AdamW/RNG; initialize23/37fresh. Evaluate fixed1/4/8/16/25/32 on800000–800099,16simulators. These conditions differ from the main length experiment, so the percentages must not be compared as a direct algorithm ranking. This experiment does not feed the main PPO heads.

## Files and input contract

- `environment.py`: current qpos30+qvel28+ctrl16; official physics and native success.
- `model.py`, `train.py`: frozen state-ACT and supervised pretraining.
- `ppo.py`: actor522inputs (state74+normalized32x14chunk), critic74inputs,201value atoms; actual-k TD/GAE and PPO.
- `rollout.py`: one batched policy, independent CPU simulators, complete on-policy episodes.
- `campaign.py`, `schedule.py`, `trace.py`: portable execution, reset isolation and compact evidence.
- `reference/`: original cluster protocols and original source entry points.

Robot and object simulator state is available to both the action generator and the horizon head. This is a privileged-state benchmark; the runnable commands in this document cover the exact-state ACT study. For the implemented perception/VLA extensions and their additional assets, see `../docs/extensions.md`. Stage labels, future demonstrations, elapsed time and language are absent from the deployed actor input. Stage information is used only to derive official success and audit results.
