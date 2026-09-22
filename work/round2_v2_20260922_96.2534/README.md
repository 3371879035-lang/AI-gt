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

The source, tests, exact frozen selection/configs, validation summaries, V2 data, environment record, exact final deployment models, and submission package are archived here.

## Exact binary artifacts

The three final deployment `joblib` files, the original V2 train/test ZIPs, and the exact 96.2534 submission ZIP are stored as base64 text so GitHub can preserve their bytes without line-ending conversion.

Restore and hash-check them with:

```bash
python work/round2_v2_20260922_96.2534/restore_artifacts.py
```

Expected SHA-256 values are frozen in `HASHES.json`.

The original full engineering ZIP is about 165 MB and is intentionally not duplicated in GitHub because it contains many intermediate CV models. Its SHA-256 is still recorded. All code, official V2 data, frozen configs/seeds, final deployment models, validation summaries, and the exact official submission needed to reproduce the 96.2534 snapshot are preserved here.

## Preservation rule

Do not overwrite this directory with later experiments. Create a new dated/versioned archive instead.
