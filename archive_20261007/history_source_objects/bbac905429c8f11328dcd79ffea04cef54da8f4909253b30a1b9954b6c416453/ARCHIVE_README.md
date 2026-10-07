# V7 multi-RSI full archive

This directory is the canonical archive for the 2026-09-23 RSI tournament that produced V7A/V7B.

## V7A — SBCO-inspired — official success
- official score: **96.3936**
- WMAPE iron: `0.036118`
- WMAPE time: `0.036010`
- parent: V6 96.3848
- formula: 50% V3 Iron + 50% latent(c=0.35); V3 Time unchanged
- exact submission ZIP is preserved as `V7A/submission.zip.b64`.

## V7B — MGM-inspired — candidate
- formula: 50% V3 Iron + 50% mean of latent c={0.25,0.35,0.45}; V3 Time unchanged
- exact candidate ZIP is preserved as `V7B/submission.zip.b64`.

## Search evidence
The tournament compared SBCO, MGM, ShinkaEvolve, DGM, DGM-aggressive and AlphaEvolve/STOP-style candidates. The full local summary and report are stored alongside this archive.

## Models
Nine fitted CatBoost models were independently rebuilt while archiving this version. Their exact SHA-256 hashes and byte sizes are in `MODEL_MANIFEST.json`; the rebuild regenerated V7A and V7B predictions exactly (max absolute diff 0.0).

The GitHub connector does not support direct local binary-file upload. Therefore the repository stores the deterministic rebuilding code, exact data/result/submission hashes, model hashes, and exact submission ZIP bytes. A binary recovery capsule is also retained outside the connector-backed tree.
