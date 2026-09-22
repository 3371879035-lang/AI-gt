# Dream-RSI-lite Round2 V2 — official 96.3589

This folder freezes the online-proven Dream-RSI-lite V2 state from 2026-09-22 so it cannot be confused with later experiments.

## Official platform result

- split: `synthetic_round2_v2`
- samples: `322`
- WMAPE iron: `0.036544`
- WMAPE time: `0.036279`
- score: **`96.3589`**
- answer SHA-256 reported by platform: `ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7`

## Frozen recipe

- Seeds: `42`, `137`, `271`.
- Iron low-dimensional features: `air_volume, oxygen, pig, total_press_diff, consumption, fuel_rate, furnace_throat_temp, hot_air_temp, all_quality, lower_press_diff, coal_rate, air_press_ratio`.
- Time low-dimensional features: `total_press_diff, furnace_throat_temp, hot_air_temp, coal_rate, all_quality, air_press_ratio, spout_no`.
- Each target uses a 5-knot cubic spline main function plus CatBoost residual family and a direct log-target CatBoost family.
- Final iron: `0.70 * (0.90 * spline-residual + 0.10 * direct CatBoost) + 0.30 * prior all-feature V1 prediction`.
- Final time: `0.70 * spline-residual + 0.30 * direct CatBoost`.

## Reproducibility

`submission.zip.b64` preserves the exact submitted ZIP bytes; `restore_artifacts.py` restores and hash-checks `submission.zip` and `result.csv`. `v1_reference_result.csv.gz.b64` likewise preserves the exact prior prediction dependency.

The exact V2 official data snapshot already exists in `../round2_v2_20260922_96.2534/data/`; this freeze intentionally references the same immutable CSV bytes rather than duplicating them.

The model-rebuild run made while archiving this version reproduced the frozen `result.csv` to a maximum absolute prediction difference of `4.990852175978944e-11` under the pinned environment in `requirements.txt`.

`MODEL_MANIFEST.json` records SHA-256 and byte sizes of the serialized fitted model files produced by that recovery run. The GitHub connector available in this chat does not accept local raw binary model files, so the opaque `.cbm/.joblib` bytes are not falsely represented as uploaded; the exact data, code, seeds, versions, output and model hashes needed to regenerate them are frozen here.

## Important

Do not overwrite this directory. Any later model is a new version/folder.
