# IOTA Final Project — Reproducing and Extending DEHP

Chenglong Zhang · 50068179 · IOTA 5201, Fall 2026 · individual project

This course project independently implements DEHP-style execution-horizon learning, first on a frozen state-conditioned ACT insertion policy, then with supervised visual state estimation and a frozen pi0.5 VLA. PPO changes **how many predicted actions to execute before observing again**. It does not update the action generator, partition expert demonstrations, or shorten a single VLA generation call.

## Recorded development results

| Study | Strongest tested fixed reference | PPO | Gain |
|---|---:|---:|---:|
| State ACT | fixed32: 61.0% | 77.3% | +16.3 pp |
| Estimated-state ACT | fixed16: 47.0% | 64.0% | +17.0 pp |
| Exact-state VLA, 20k | fixed50: 59% | 71% | +12 pp |
| Estimated-state VLA, 20k | fixed50: 54.3% | 66.3% | +12.0 pp |

ACT and estimated-state VLA means use RL seeds 11/23/37 on 100 shared conditions; these are not 300 independent conditions. Exact-state VLA has one seed per base checkpoint. Cross-study bases/observation paths/pools differ. All scores are development results; final200 remains unopened. This reproduces the method's core finding in our setting, not the original DEHP benchmark numbers. See [source results](results/course_overview.json).

## Download and check the results (no weights or ML dependencies)

```bash
git clone https://github.com/clzJY/IOTA-Final-Project.git
cd IOTA-Final-Project
python code/scripts/verify_results.py
python code/scripts/verify_extensions.py
```

## Install the executable ACT package

Python 3.11 is recommended. Select the appropriate PyTorch CUDA wheel for your machine; CPU checks also work.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
python -m pip install -e code --no-deps
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m unittest discover -s code/tests -p 'test_state_act*.py' -v
python -m unittest discover -s code/tests -p 'test_schedule.py' -v
python code/scripts/smoke_insertion.py
```

The smoke check uses actual MuJoCo insertion physics, a freshly initialized ACT/length head and CPU inference. It verifies loading/stepping/shapes, not task success. See [code instructions](code/README.md) to collect demonstrations, train ACT and train the 2000-round horizon PPO recipe.

## Checkpoints and full evaluation

Weights are **not included** in GitHub and are **not hosted on Hugging Face** for this homework. Request them from Chenglong Zhang via GitHub @clzJY / a repository issue. Place the matching state-ACT files under code/checkpoints/ and check manifest hashes:

```bash
cd code
python scripts/evaluate_head.py --seed 11 --output runs/recheck_seed11 --workers 16
```

See [checkpoint access and identities](docs/checkpoints.md) and [visual/VLA dependencies and interfaces](docs/extensions.md). The perception and VLA implementations are included; full heavyweight VLA execution requires matching externally supplied assets and a compatible JAX environment. Archival multi-server launchers are references, not portable automatic job schedulers.

## What is implemented

* Categorical SMDP-PPO over every h in 1..H; uniform initialization, sparse binary success, actual-duration discounting, state-only 201-atom critic.
* Frozen state ACT: H32, 14 joint/gripper targets, no temporal ensembling.
* Supervised two-frame/two-view ResNet18 object pose/velocity estimator; measured robot48 + estimated object26.
* Frozen pi0.5: H50/flow10, RGB + robot14 + fixed insertion instruction; state affects its horizon head, not the VLA generator.
* Source result verification, checkpoint identities, causal observation tests and original ACT environment assets.

The native VLA integration and pipeline modules are the implemented scientific sources; they do not expose private SSH registries or launch existing experiments. Report, slides and video are undergoing author review and are not a final submission in this repository.

## Attribution

DEHP: Y. Zhao et al., [Dynamic Execution Horizon Prediction for Chunk-based Robot Policies](https://arxiv.org/abs/2606.11408). Independently implemented from the paper; not official DEHP code.

ACT environment assets derive from [tonyzhaozh/act](https://github.com/tonyzhaozh/act), MIT license included. Modified OpenPI sources retain their [upstream Apache license](code/vendor/pi05_native/OPENPI_LICENSE) and Gemma notice. See THIRD_PARTY_NOTICES.md. No claim of real-robot evaluation or first adaptive-horizon VLA method is made.
