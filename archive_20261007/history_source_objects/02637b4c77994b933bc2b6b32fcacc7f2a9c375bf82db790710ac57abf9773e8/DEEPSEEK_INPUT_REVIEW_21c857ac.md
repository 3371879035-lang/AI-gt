# External DeepSeek prediction-package review — 2026-09-23

Attribution to DeepSeek is user-provided. This is an artifact/evidence review, not a benchmark of language models or RSI frameworks.

## Received artifact

- Uploaded ZIP: `77cccf45-f8c0-458f-9fbe-29e9235e02b0.zip`, 7,109 bytes.
- ZIP SHA-256: `21c857ac5f8b6896519916285d60c5588efce5a8497e3310d441ffb7af458661`.
- Its only member is `result.csv`, SHA-256 `d823b75e2337d726a7e3eb9fee68fa56dabc9ee9499e765027fbb6d526bdc857`.
- Columns: sample_id, pred_tap_iron, pred_tap_time_len.
- 322 unique IDs; exact official test ID set and order; finite, nonnegative predictions; no missing values.
- NO training/inference source, fitted models, validation labels, fold IDs or OOF predictions were supplied in this ZIP.
- Local score and official score for this received artifact are UNKNOWN. This is not evidence that the predictor is worse than V8.

A prediction-only ZIP is normal for the leaderboard submission format. It is insufficient by itself for local comparative scoring or model reproducibility review.

## Numerical differences — not prediction errors

After aligning by sample_id:

| DeepSeek minus reference | Mean absolute Iron difference (tonnes) | Mean absolute Time difference (minutes) |
|---|---:|---:|
| V7A | 1.888011 | 0.002909 |
| V8 | 1.598145 | 0.481348 |

DeepSeek Time is close to, but NOT identical to, V7A Time. These differences do not establish accuracy, error complementarity, a generation recipe, or an expected leaderboard score.

## V8 evidence recheck performed in this review

- Recomputed scores from archived row-level OOF predictions, not a new model-selection experiment.
- Development pooled OOF: V7A 96.28903303 -> V8 96.33350023, gain +0.04446720; 5/5 folds positive.
- Frozen-configuration repeat pooled OOF: V7A 96.29376725 -> V8 96.33232851, gain +0.03856126; 5/5 folds positive.
- These use historically exposed training rows; no independent pristine-test guarantee.
- All 45 hashed members of the full V8 code/model package matched PACKAGE_MANIFEST.json.
- Reran existing V8 tests: 14 passed, 0 failed.
- Loaded the saved V8 pipeline in a new process using a directory containing ONLY test_samples.csv and test_features.csv. No retraining or test labels.
- Reloaded predictions differed from the frozen V8 CSV in one last-decimal cell, max absolute difference 9.99875737761613e-11. Numerical agreement passed the 1e-8 tolerance; byte-identical reproduction did NOT hold in this rerun.
- Original frozen V8 submission was NOT overwritten or repackaged. Its ZIP SHA-256 remains `dc53ef89d7ad71c40c1479f48ee9ee1fc99a6ac8af5e90efe7203b5828192737`.

## Decision

Prefer the already frozen V8 for a remaining official submission if the DeepSeek source/OOF cannot first be obtained. This is an evidence-and-reproducibility-based choice, not proof V8 outperforms DeepSeek. Do not create an unvalidated blend merely because the test predictions differ.

For a fair comparison, obtain the source that generated this exact DeepSeek CSV, parameters/environment, and preferably sample_id/fold/true/predicted values for out-of-fold training predictions. Re-evaluate on the same folds before selecting or blending.

No official platform submission was made during this review. Official best remains V7A 96.3936; V8 remains unscored. This GitHub document stores the review and hashes, not the uploaded DeepSeek ZIP bytes.

## Sources

- Official scoring and reproduction rules: https://www.aicomp.cn/tracks/tracks-6/4177.html
- Cross-validation/model selection: https://scikit-learn.org/dev/modules/cross_validation.html
- Leakage boundaries: https://sklearn.org/1.8/common_pitfalls.html
