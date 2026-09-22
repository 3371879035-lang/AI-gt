# Dream-RSI-lite Round2 V3 — time-surface candidate

This folder freezes the V3 candidate created after the online-proven V2 score of 96.3589. **V3 was not yet submitted when this snapshot was created, so this folder intentionally does not claim an official score.**

## What changed from V2

- Iron is frozen exactly from V2; do not retrain or alter it when reproducing this candidate.
- Time keeps the same seven core features as V2.
- A dominant nonlinear 2D tensor-spline surface is added for `coal_rate × all_quality`.
- Interaction spline: 6 quantile knots, cubic degree, Ridge alpha 100.
- Because the explicit main function is stronger, the residual CatBoost is simplified to depth 2, 1800 iterations, learning rate 0.025, L2 20.
- Direct log-target CatBoost remains depth 4, 1100 iterations, learning rate 0.035, L2 6.
- Final time prediction remains `0.70 * surface+residual family + 0.30 * direct CatBoost`.
- Seeds: `42`, `137`, `271`.

## Validation evidence frozen before any V3 leaderboard submission

- Fresh 303: V2 `96.3819685491` -> full V3 `96.4140347246`; after the final decision to roll back iron, expected gain from time-only change was about `+0.0350`.
- Fresh 304: V2 `96.2595454087` -> full V3 `96.3238012666`; time-only expected gain about `+0.0660`.
- Old 551 confirmation set: time WMAPE `0.0387913690` -> `0.0382460574`, score contribution about `+0.02727`.

The final governance decision was therefore: **keep V2 iron untouched and upgrade only time**.

## Reproducibility

`submission.zip.b64` preserves the exact frozen candidate submission bytes; `restore_artifacts.py` restores and hash-checks `submission.zip` and `result.csv`.

The exact official V2 data snapshot is already archived in `../round2_v2_20260922_96.2534/data/`. The immutable iron source is the official V2 result restored from the sibling `dreamrsi_round2_v2_20260922_96.3589/` folder.

The archive-time rebuild reproduced the frozen V3 candidate `result.csv` to a maximum absolute prediction difference of `4.999378688808065e-11` under the pinned environment.

`MODEL_MANIFEST.json` records hashes/sizes for the fitted additive spline, 2D interaction surface, and six CatBoost models produced during the recovery build. The GitHub connector used here cannot push local raw binary model files, so the deterministic model recipe, exact data source, seeds, environment, result, and binary hashes are frozen instead of pretending those bytes were uploaded.

## Important

This is a candidate snapshot, not an official-score release. Never overwrite it with a later V3/V4 experiment.
