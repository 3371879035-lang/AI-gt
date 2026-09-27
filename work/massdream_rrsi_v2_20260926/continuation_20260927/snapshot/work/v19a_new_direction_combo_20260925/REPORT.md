# Post-V18E parallel study: V19A new-direction combination

Date: 2026-09-25.

## Status

V19A_new_direction_combo_probe is **probe_unscored**, not an official champion. The current official best remains V18E=96.4745 (Iron .035140, Time .035371). V18F was withdrawn without submission, not scored as a failure. No new leaderboard request was made by this study.

## Actual execution

Four worker processes, one numerical/model thread each; logged peak concurrency=4.

- 134 distinct recipes; 428 completed candidate/fold fitting tasks.
- Initial 58: Time SVR 24, symmetric-quantile predictors 12, linear-leaf trees 8, spout-specific models 6, inner-OOF residual models 8.
- Then 24 executed replay-selected descendants, 30 Iron recipes, 4 bagged Time SVR recipes, 18 reverse-target recipes.
- Candidate/fold tasks: 268 screening, 110 historical critic, 50 final component fits.
- Ten fresh-partition full V18E ancestor fits and two historical full-pipeline cold checks counted separately. Inner-OOF preparation used 51 Time ancestor fits. Full-data deployment, cold-start delivery checks, and five repeated research components are not added to the 428 count.
- Fixed-weight rescoring, 384 development portfolios and 84 replay simulations are not model training tasks.

Seven scheduling policies were replayed twelve times each over the observed initial results. The selected epsilon=0 / bonus=.003 rule executed 24 of 43 descendant proposals; 19 remain unknown. Launch-time history was checked against future-result contamination. This is a family-pool engineering adaptation, not the complete original Dream-RSI agent discovery-tree implementation. No external LLM autonomously rewrote arbitrary code, and no equal-compute efficiency superiority was established.

## Frozen final comparison

Before fitting the final two five-fold partitions (260925821 and 260925823), components and five portfolios were frozen. Each outer fold cold-trained the complete V18E ancestry and competing components using its training rows. Residual fitting used three-fold Time-parent OOF predictions generated entirely within those outer training rows. Cross-target reconstruction uses predicted parent targets, never the held-out true other target.

All values below are LOCAL mean total-score differences versus the matching V18E baseline, not forecasts of official score.

| Portfolio | Partition A | Partition B | Combined | Positive folds | Worst fold |
|---|---:|---:|---:|---:|---:|
| Time portfolio, 10% | +.000140 | +.001068 | +.000604 | 6/10 | -.003635 |
| Iron replacement, 50% | +.000825 | +.001433 | +.001129 | 6/10 | -.001473 |
| Both blocks, half strength | +.000966 | +.002501 | +.001734 | 6/10 | -.001810 |
| **Both blocks, stronger (V19A)** | **+.000510** | **+.004011** | **+.002260** | **6/10** | **-.004242** |
| Single Time-SVR control | -.003898 | -.004429 | -.004164 | 4/10 | -.023091 |

The initially promising single Time SVR failed; it is not included in the selected deployment. The stronger combination has higher pooled mean but a worse first partition and larger downside than the half-strength combination. It is a weak-evidence probe, not a confident upgrade.

Predeclared heuristic probe gate: both partition means positive, pooled gain >=.001, >=6/10 positive folds, worst >=-.01. Three portfolios passed; the highest pooled mean was selected. These conditions are not a calibrated confidence guarantee. All partitions reuse the same 2,754 historical rows; history-wide recipe selection is not fully nested and choosing among final portfolios remains conditional selection.

## Exact deployment

Use the frozen parent E predictions for every component; there is no feedback cycle between the new outputs.

Iron:
`I19 = I_E + .15 * (I_newCat - I_oldCat)`.

- newCat: three seeds 42/137/271; CatBoost MAE; depth3; 700 iterations; learning_rate=.035; l2=10; 13-feature UC; target exp(log(I)-.35*log(T)); reconstructed with predicted E Time.
- oldCat: E's existing single-seed42 depth4/350iter MAE log-latent CatBoost with the original engineered features.

Time:
`T19 = .8*T_E + (.2/3)*(T_group + T_residual + T_reverse)`.

- Group: global and spout-specific pressure P-splines pooled 50/50, 7 knots, main alpha10, interaction alpha1.
- Residual: depth1 CatBoost on train-internal OOF log-Time residuals, Huber delta=.035, 300iter, seed193, lr=.025, l2=30.
- Reverse: additive/pair-kernel SVR on log(T)-.5log(I), reconstructed with predicted E Iron; C3, epsilon=.025, gamma=.25, tol1e-6, max_iter100000.

This changes both targets and is not further scaling of the V18D-minus-V17 direction. Relative to exact E test predictions, mean/max absolute changes are .542046/2.054316 tons for Iron and .144751/1.071863 minutes for Time.

## Solver and verification limitations

188 candidate-task logs contain warnings, principally SVR reaching the fixed max_iter budget. The selected reverse SVR also warns in full-data training. Its finite iteration budget is part of the frozen recipe; we did not quietly change it after evaluation. Deterministic reproduction is not a claim of complete solver convergence. The linear-leaf tree exploration used unscaled features, so its results do not invalidate the entire model family.

Verification actually completed:
- 16 tests passed in both workspace and fresh extraction of the delivered code/model ZIP.
- 3,044 single-map score rows independently recomputed; max discrepancy 2.8514e-14.
- 50 final portfolio scores independently recomposed and recomputed; max discrepancy 1.3011e-14.
- Outer/inner row isolation and coverage, final freeze chronology and replay histories checked.
- Five real final-fold components repeated: fitted prediction, reload and single-row/batch differences all 0.0.
- Exact E full-data reconstruction checked to max difference ~1.41e-10.
- Initial deployment reused a verified frozen V17, but a separate source-only directory then retrained ALL ancestors and new components from official CSVs, without prior models or reference predictions. Cold result vs delivered prediction max difference 1.000444171950221e-10, mean 3.1052041545391706e-13.
- Direct loading from the actual delivered ZIP reproduced its reference byte-for-byte.
- No new cross-machine GitHub Actions CI; no second full rerun of all 428 research tasks.

## Exact artifacts and storage boundary

Leaderboard submission:
- filename: V19A_new_direction_combo_probe/submission.zip
- SHA256: 19f1f56b787da6631019c0ee7f9cac527f47633244f660cf6eddfa466133fdfb
- result.csv SHA256: 0c5d4260ccfb1ff43d4a83ce3cbebf0996a5f58b135b8219966904b8256e607c
- 322 ordered unique IDs; positive finite predictions; ZIP root contains only result.csv; CRC verified.

Standalone code/model conversation attachment:
- V19A_new_direction_code_model.zip
- 6,000,118 bytes, 40 members
- SHA256: 98b6f8e4a2fe7dc3ed47600ff934b8dc0fbb92c80e7d81c97169868b62f62108

Full research conversation attachment:
- Post_V18E_Parallel_Research_20260925.zip
- 19,874,974 bytes, 1,526 members
- SHA256: c57885eff232abb499a0abdddfa501697923ddb0f3b7ae45c4763d965853ae5e

ZIP CRC and all per-file manifest hashes/sizes were checked. The code/model attachment contains all ancestor/new source, dependency pins, official CSVs, fitted model, audit reference and commands for training/loading. The research attachment adds all configurations, row splits, raw predictions, warnings, traces and evidence. This GitHub directory stores the report, configuration/status and fingerprints, NOT these full binary attachments. Do not represent a report upload as a complete source/model upload. The decision source in the research archive is results/DECISION.json.

## Primary method background

- Dream-RSI authors: https://arxiv.org/abs/2609.14858
- RRSI official implementation: https://github.com/google-research/rrsi
- scikit-learn SVR: https://scikit-learn.org/1.5/modules/generated/sklearn.svm.SVR.html

References support method background only; the experimental numbers above come from saved computations. No assertion of guaranteed improvement, 97-point attainment, or a noise ceiling is made.
