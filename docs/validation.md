# Download verification (3 December 2026)

The public repository was cloned again from GitHub and installed from that fresh clone. Verification used CPU only, with PyTorch 2.7.1 and a separate MuJoCo 2.3.7 / dm-control 1.0.14 overlay. Existing PyTorch dependencies were reused; this was not a clean-slate VLA installation.

* 17 unit/contract tests passed, including actual-duration returns, frozen-generator isolation, causal frame pairing, no object-truth messages, and disjoint condition streams.
* The standard-library verifiers checked 9600 ACT milestone rows and 3600 visual ACT/VLA endpoint rows, plus all four exact-state VLA checkpoint summary counts.
* The weight-free CPU smoke created a real MuJoCo insertion environment, generated a finite 32x14 ACT chunk, sampled a uniform-initialized horizon and advanced physics.
* Separately, using privately available state-ACT/base and seed-11 PPO weights, both fixed32 and PPO completed reset500000 through the full 400-control budget on CPU. Both were unsuccessful on that one smoke condition; this is an interface check, not a score estimate. Weights were not committed.

A full GPU VLA forward pass or scientific retraining was not repeated for this code release. Numerical trajectories can change with software/hardware. No final holdout condition was opened.
