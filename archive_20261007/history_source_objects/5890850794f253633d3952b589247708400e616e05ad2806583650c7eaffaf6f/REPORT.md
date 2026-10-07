# Post-V17 parallel Dream-RSI / RRSI study — 2026-09-25

## Status

Official best remains **V17 = 96.4662**, Iron WMAPE 0.035305, Time WMAPE 0.035371. This study did not submit to the leaderboard and did not replace CURRENT_BEST.

One **experimental, unscored probe**, `P18T_time_spline_probe`, was exported. It is NOT an officially promoted V18 and does not have a predicted official score. Its final local mean gain is only +0.00058424, weaker than V17's pre-submission evidence. Do not present it as a substantial upgrade.

## Actually executed

Four worker processes, one numerical/model thread per worker. Six distinct research directions were exercised:

| Family | Declared configurations actually fitted |
|---|---:|
| Iron resampling / aggregation / refitted or fixed basis | 27 |
| Time pressure-spline resampling / random weights | 29 |
| Time tensor identifiability and smoothing structure | 20 |
| Joint-target / robust or target-weighted loss | 18 |
| V10 ancestor additive Time-kernel resampling | 14 |
| Resampling the entire V17 pipeline | 2 |
| Total | 110 |

There were **330 candidate/fold fitting tasks**: 128 initial, 24 ancestor-kernel screens, 64 automatically selected descendant screens, 80 historical critic fits, 4 full-pipeline ensemble fits, and 30 final source-component fits. Multiple mapping/weight scores are not counted as extra model fits.

The four full-pipeline ensemble tasks internally trained 8 complete V17 members each, or 32 full member fits. These are included within those four tasks, not 32 additional candidate recipes. Eleven complete fold-local V17 baselines were rebuilt separately: one historical cache cross-check and ten final folds. Six other historical folds reused checked V16 predictions and trained their V17 additions only on their fitting rows.

## Automated replay and bounded multi-line allocation

The first 76 completed configurations formed the replay history. Twelve scheduling presets were compared over twelve randomized replays each: 144 simulations. The deployed policy used epsilon 0.25, UCB coefficient 0.003, a two-descendant floor per family, and a 40% budget-share cap.

The numerical program generated and deduplicated 138 descendant proposals by mutating historical parents, and actually executed 32: Time bags 13, Iron bags 11, Time structure 4, joint loss 2, ancestor kernel 2. The other 106 proposals have unknown outcomes. Launch-time known history and completed observations are saved; all 144 replay sequences were independently repeated exactly.

The assistant authored the model families, hypotheses and mutation grammar. No external LLM autonomously rewrote arbitrary code. These are engineering adaptations, not executions of the complete official Dream-RSI/RRSI frameworks. No controlled causal efficiency advantage is established.

## Frozen final audit

Protocol SHA-256:
`b3562b8160e34ba8e9be0ee01c84623bea4cb1fb3822a1aa5de940208dda9809`

Two five-fold partition seeds: 260925011 and 260925017. All V17 ancestors and candidate source components were refitted inside each training fold. Final mappings and weights were fixed before these partitions were evaluated; no global OOF-trained ensemble coefficients were used.

All values below are LOCAL mean total-score differences versus the matching fold-local V17:

| Fixed procedure | Partition A | Partition B | Positive folds |
|---|---:|---:|---:|
| Iron median ensemble | -0.000082 | +0.000410 | 7/10 |
| Time spline structure | +0.001027 | +0.000142 | 8/10 |
| Ancestor Time kernel ensemble | +0.000111 | -0.000299 | 6/10 |
| Larger ancestor step | -0.000200 | -0.000553 | 5/10 |
| Fixed three-line combination | +0.000863 | +0.000288 | 6/10 |
| Larger-step three-line combination | +0.000597 | +0.000012 | 5/10 |

The predeclared PROBE heuristic was positive mean in both partitions, at least 6/10 positive folds, and worst gain >= -0.015. Only Time-only and the fixed three-line combination meet it. Neither meets the stronger +0.01-per-partition gate. The Time-only result averages +0.0005842428356075402 with worst -0.008838303718817997. The combination averages +0.0005754189375082319 with worst -0.007496489900788106.

Only the simpler Time-only procedure was exported. More components did not show stronger evidence. Early Time-bag signals failed the historical critic. The full-pipeline bagging branch only ran historical two-fold screens and was not promoted to final evaluation.

Both final partitions reuse the same 2,754 historical observations after extensive adaptive research. They are not new independent datasets. The eligibility rules and fold counts are decision heuristics, not calibrated post-selection guarantees.

## P18T frozen recipe

Source component: `N56874854b89e`. It keeps the same ten V16 Time predictors and the same three interactions:

- coal_rate x all_quality;
- lower_press_diff x coke_rate;
- upper_press_diff x coke_rate.

The retained change is modest: 21 spline knots instead of 17, main roughness 10 unchanged, interaction roughness 3 instead of 1. No ANOVA constraint in this final component.

`Iron_probe = Iron_V17`

`Time_probe = Time_V17 + 0.35 * (Time_spline21 - Time_spline17)`

The changed Time is NOT propagated back to Iron. Inference uses trained models, not saved prediction lookup tables. The test-input Time perturbation has mean absolute size 0.09891008596505056 minutes and maximum 0.504495516892348 minutes. Iron is exactly unchanged relative to the freshly rebuilt V17; differences of about 1e-10 from the original official CSV are numerical reproduction differences.

Exact submission ZIP SHA-256:
`833dabe0cf761028dd624f08010d43a98fab96610a4ce238aefbde8b4b4de477`

Exact result.csv SHA-256:
`04621a0ba4f6b98debc1d6626368f812465e8efc9dc8f0fae2c50d1bc829f866`

## Verification actually completed

- 20 research tests passed in the workspace and in a fresh extraction.
- 3,068 mapping-score rows independently recomputed; maximum score discrepancy 2.842170943040401e-14.
- 60 final predictions checked with separately written direct formulas; maximum prediction discrepancy 1.1368683772161603e-13; split IDs, frozen protocol and decisions matched.
- Entire P18T full-data pipeline cold-trained once, including all V17 ancestors; saved model loaded for prediction. Rebuilt V17 maximum difference from its exact official reference: 1.255671122635249e-10.
- Time component repeated once, and independently fitted via the research entry once: both log-prediction differences were 0.0.
- Single-row/batch prediction difference: 2.7284841053187847e-12. Reordering check passed.
- 322 unique ordered IDs, finite positive outputs, result.csv-only ZIP and CRC checked.
- Fresh extraction of the standalone code/model package predicted the identical exported P18T CSV; four deployment tests passed.
- No new cross-machine GitHub Actions CI; no claim of repeating all 330 research fits.

## Deliverables and archive boundary

Complete research attachment:
`Post_V17_Parallel_Research_20260925.zip`
- bytes: 12180379
- members: 1328
- SHA-256: `748a7bfb2d6f5aa372c0e062724d4cf7ec286f5397dd510522f516c4ecd83452`
- all 1327 per-file hashes/sizes verified after fresh extraction.

Standalone code + trained model + official data attachment:
`P18T_time_probe_code_model.zip`
- bytes: 5062537
- members: 32
- SHA-256: `827aef7a06646fe759c7a7f3704e2f07b0223b1553b568b166c9029ca2e0c10a`
- all 31 per-file hashes/sizes verified after fresh extraction.

Competition result attachment:
`P18T_time_probe/submission.zip` (only result.csv).

This GitHub directory stores the report, fixed configuration and artifact fingerprints, NOT those full binary packages. Use the conversation attachments for complete local replay and new-probe cold-start reproduction. The current official champion remains reproducible from the existing V17 final_repro directory in this repository.

## Primary method background

- https://dream-rsi.com/ — history replay covers the realized discovery space.
- https://github.com/google-research/rrsi — open edit space with regularized proposal/selection.
- https://stat.ethz.ch/R-manual/R-devel/library/mgcv/html/te.html — background for constrained tensor experiments, not used in final P18T.
- Breiman (1996), Bagging predictors, DOI 10.1007/BF00058655.

References support method background, not this study's measured counts or scores.
