# Round 2 V2 archive — official score 96.2534

This directory freezes the independent V2 solution used by team **求放过** on 2026-09-22.

## Official platform result

- split: `synthetic_round2_v2`
- samples: `322`
- WMAPE iron: `0.037244`
- WMAPE time: `0.037689`
- score: `96.2534`
- answer_sha256: `ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7`

The exact submitted ZIP is under `release/`.

## Model recipe

The frozen submission is a target-specific ensemble trained only on the official V2 data:

- Iron: 50% log-target spline + residual tree, 20% log-target CatBoost, 30% multi-target CatBoost.
- Time: 4/19 raw log-target CatBoost, 4/19 structure-feature log-target CatBoost, 4/19 physics-feature log-target CatBoost, 7/19 log-target spline + residual tree.
- Each component averages seeds `42`, `137`, and `271` before model-family blending.

The source, tests, exact frozen selection/configs, validation summaries, official V2 input ZIPs, environment record, and submission package are archived here.

## Important preservation note

The original full engineering snapshot also contains trained `joblib` CV/deployment models. Its SHA-256 and byte size are recorded in `records/HASHES.json`. The GitHub connector used for this archive cannot efficiently stream the large binary model snapshot, so this repository archive preserves the exact data + code + frozen configs + seeds + submission needed to reproduce the official result, while the full local engineering archive remains the canonical binary-model snapshot for this conversation.

Do not overwrite this directory with later experiments. Create a new dated/versioned archive instead.
