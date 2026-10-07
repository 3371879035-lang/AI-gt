# Dream-RSI-lite Round2 V3 — official 96.3723

This folder was frozen as the V3 time-surface candidate before leaderboard submission. The exact frozen submission was subsequently scored by the platform and is now **officially verified at 96.3723**.

## Official platform result

- split: `synthetic_round2_v2`
- samples: `322`
- WMAPE iron: `0.036544`
- WMAPE time: `0.036010`
- score: **`96.3723`**
- answer SHA-256 reported by platform: `ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7`
- frozen submission ZIP SHA-256: `554d61d97e71b0b7fbd3e0f81ca0af89479081dd5356942304a2afec5162c343`
- frozen result CSV SHA-256: `9d46b949fb8786a526adb4475955abe17cad0d1e27199d7ce090580974b5533a`

## What changed from V2

- Iron is frozen exactly from V2; the online iron WMAPE remained `0.036544`.
- Time keeps the same seven core features as V2.
- A dominant nonlinear 2D tensor-spline surface is added for `coal_rate × all_quality`.
- Interaction spline: 6 quantile knots, cubic degree, Ridge alpha 100.
- Because the explicit main function is stronger, the residual CatBoost is simplified to depth 2, 1800 iterations, learning rate 0.025, L2 20.
- Direct log-target CatBoost remains depth 4, 1100 iterations, learning rate 0.035, L2 6.
- Final time prediction remains `0.70 * surface+residual family + 0.30 * direct CatBoost`.
- Seeds: `42`, `137`, `271`.

## Validation evidence frozen before leaderboard submission

- Fresh 303: V2 `96.3819685491` -> full V3 `96.4140347246`; after rolling back iron, expected gain from time-only change was about `+0.0350`.
- Fresh 304: V2 `96.2595454087` -> full V3 `96.3238012666`; time-only expected gain about `+0.0660`.
- Old 551 confirmation set: time WMAPE `0.0387913690` -> `0.0382460574`, score contribution about `+0.02727`.

The final governance decision was therefore: **keep V2 iron untouched and upgrade only time**. The official result validated that decision: total score improved from V2 `96.3589` to V3 `96.3723`.

## Reproducibility

`submission.zip.b64` preserves the exact frozen candidate submission bytes; `restore_artifacts.py` restores and hash-checks `submission.zip` and `result.csv`.

The exact official V2 data snapshot is archived in `../round2_v2_20260922_96.2534/data/`. The immutable iron source is the official V2 result restored from the sibling `dreamrsi_round2_v2_20260922_96.3589/` folder.

The archive-time rebuild reproduced the frozen V3 `result.csv` to a maximum absolute prediction difference of `4.999378688808065e-11` under the pinned environment.

`MODEL_MANIFEST.json` records hashes/sizes for the fitted additive spline, 2D interaction surface, and six CatBoost models produced during the recovery build. The GitHub connector used for the archive could not push local raw binary model files, so the deterministic recipe, exact data source, seeds, environment, exact result/submission bytes, and binary model hashes are frozen instead.

## Important

Do not overwrite this directory with later V4 experiments.
