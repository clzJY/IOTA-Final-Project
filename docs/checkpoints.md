# Checkpoint access

Contact Chenglong Zhang through GitHub @clzJY / a repository issue. This homework repository intentionally does not upload weights to GitHub or Hugging Face.

Request the complete matching bundle, not an arbitrary base:

* State ACT: base_ACT_10k.pt and head_seed{11,23,37}_round2000.pt. Check `code/checkpoints/manifest.json` for filenames, byte counts and SHA-256. Place files under code/checkpoints/.
* Visual ACT: same frozen ACT, pose_f2 estimator (with frame metadata and normalizers), and matching visual horizon heads.
* VLA: official pi0.5 base/tokenizer assets (subject to their own terms), insertion checkpoint at 5k/10k/15k/20k with protocol/manifest, fixed training-only statistics, and matching PPO heads. Visual VLA also requires pose_f2.

Expected original 20k VLA training state SHA-256: `55e804536949d2cc3b9cdcc6d4056f247f18905e38b95d42ea0d671cf2764c46`.

The file layout in the returned bundle and protocol must agree. `IOTA_PI05_ASSET_MAP` maps archival source/base/tokenizer paths in the checkpoint protocol to local paths; see docs/extensions.md. Restore a horizon head only with its bound base, observation mode and statistics. Inference-only exports cannot resume optimizer training.

No held-out final200 results are included; the holdout was unopened for this report.
