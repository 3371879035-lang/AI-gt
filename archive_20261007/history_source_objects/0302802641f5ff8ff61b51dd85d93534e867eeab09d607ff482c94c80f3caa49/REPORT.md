# Heterogeneous-risk Dream-RSI/RRSI study — 2026-09-25

## Decision

No new workflow qualified for recommendation. No leaderboard submission was made and no new numbered submission was generated. Official best remains V18E=96.4745. The existing V19B remains an unscored fallback, not a champion.

This study actually ran four different exploration lanes: conservative sparse nonnegative combinations; aggressive signed combinations with larger delta-weight L1 budgets; trainable sample-level softmax gates; and sample-level advantage gates. Four numerical Python worker processes are not four external LLM agents.

## Training and isolation

The atom pool contained 12 prediction vectors: E, V16, V17, raw joint IMQ, spout model, reverse35 SVR, reverse50 SVR, direct Time SVR, a new Iron CatBoost component, two Time CatBoost components and a Time P-spline. All ancestors and additional experts were refitted within each inner/outer training split.

Each outer fold produced three-fold inner OOF predictions for fitting weights and gates, and a separate outer-validation prediction bank. Training of gates, preprocessing, duplicate removal, sparse support selection and coefficient estimation used only the outer training rows and their inner OOF predictions. No globally fitted OOF weights were reused as though their fitting labels were outer holdout labels.

There were 86 workflow configurations, including shrinkage/temperature/propagation variants. Ignoring such inference mappings leaves 34 different meta-learning fit recipe signatures. Neither number represents statistically independent models.

Completed counts:
- 510 workflow/fold evaluations: 430 development and 80 final.
- 650 actual single-target meta fit calls; 320 distinct fit-recipe/target/fold signatures. Repeated fitting is not counted as new independent recipes.
- 50 fixed-control rescoring tasks.
- 15 outer prediction banks, containing 60 successful complete E-ancestry fits and 480 additional expert-fitting routines. An expert routine can internally contain several estimators.
- Four risk-lane meta tasks ran concurrently. Initial development bank preparation also reached four workers. Final bank preparation hit an out-of-memory process failure at four workers in the 4 GiB environment; identical recipes were successfully retried with two bank workers. The four meta-model lanes remained parallel. Unaccounted partial fits before interruption are excluded from successful totals; failure logs are retained.

## Replay and actual descendant selection

After 54 root workflows completed, six scheduling rules were replayed 12 times each over observed outcomes: 72 replay simulations. The selected rule was greedy on this replay set.

An ExtraTrees numerical surrogate trained on observed development mean/worst-fold feedback assigned uncalibrated priorities to 190 mutant proposals. Each risk lane retained eight execution slots, resulting in 32 executed descendants and 158 unexecuted proposals with unknown real outcomes. Launch histories and replay histories were checked for future-result contamination. Different lanes used different mean/tail/uncertainty preferences.

These are engineering adaptations of programmable exploration, replay and regularized selection, not execution of the complete original Dream-RSI/RRSI agent frameworks. No external LLM rewrote arbitrary code, and no controlled equal-budget superiority over random or exhaustive search was established.

## Final frozen comparison

Eight workflow finalists and five fixed controls were frozen before the final two five-fold prediction banks were trained. Partition seeds: 2609251709 and 2609251721. All differences below are LOCAL total-score differences versus the matching fold-local V18E, not forecasts of official scores.

| Workflow | Partition A | Partition B | Pooled mean | Positive folds | Worst |
|---|---:|---:|---:|---:|---:|
| Existing V19B control | +0.000596 | +0.002267 | +0.001432 | 7/10 | -0.002470 |
| Conservative Hb376cff9e6de | -0.000013 | +0.000421 | +0.000204 | 8/10 | -0.001353 |
| Advantage gate Hd9f93464c1d0 | -0.000782 | +0.000603 | -0.000090 | 6/10 | -0.004528 |
| Softmax gate H2aa9856e81e9 | -0.000822 | +0.000239 | -0.000292 | 5/10 | -0.004219 |
| Signed combination H71848a27b921 | -0.001077 | +0.000440 | -0.000318 | 7/10 | -0.005628 |
| Time blend increased to 40% | -0.008673 | -0.001517 | -0.005095 | 3/10 | -0.021705 |
| Larger signed combination H8c9af2e22701 | -0.007088 | -0.003644 | -0.005366 | 4/10 | -0.027388 |
| Larger softmax gate Hea8aa74fdc3c | -0.008699 | -0.002941 | -0.005820 | 2/10 | -0.028308 |
| Large cross-family fixed replacement | -0.018149 | -0.010280 | -0.014215 | 3/10 | -0.037511 |

All 13 final procedures are recorded in the attached FINAL_SUMMARY.csv. The best new pooled mean was only +0.000204 and did not beat the existing V19B. The predeclared practical gate required both partition means positive, mean vs E at least +0.001, at least 7/10 positive folds, worst at least -0.01 and mean vs B at least +0.001. No new procedure passed.

The gate is heuristic, not a calibrated confidence bound. Both partitions reuse the same 2754 historical observations, and history-wide recipe selection was not fully nested. These results do not prove a noise ceiling or that conservative strategies always win.

## Correction to the earlier leaderboard trajectory critic

A normalized positive distance-weighted average of historical official scores cannot exceed the highest score supplied to it. Its failure to forecast a record cannot reject a new record candidate. Anti-alignment with a previous successful prediction update also does not establish increased error. This study did not train or rank gates using that surrogate, test prediction geometry, inferred hidden labels or official-score targets. Existing official feedback only identifies the incumbent and records history.

## Verification and solver caveats

- 18 tests passed in the workspace and again in a fresh extraction of the delivered research ZIP.
- 15 nested banks passed row provenance/coverage checks.
- 560 score rows were independently recomposed and recomputed; max discrepancy 2.842170943040401e-14.
- Four real fold-local lane representatives, five target models total, repeated fitting, save/load and single-row/batch checks with 0.0 prediction differences.
- Frozen E direct-load prediction vs exact official E CSV: max difference 1.4102852219366468e-10.
- 195 softmax optimizer calls included 41 without full success status; 60 bank expert routines recorded warnings, chiefly fixed-budget SVR termination. Logs are retained; reproducibility is not a claim of full optimization convergence.
- The existing V19B was additionally rebuilt from official training data with no old fitted models or reference predictions provided during fitting. Saved/reloaded output vs the original B CSV: max difference 2.000888343900442e-10, mean 3.9596472408719036e-11. This deployment check is not included in the research fitting counts.
- The exact B submission ZIP remains unchanged and its CSV/ZIP hashes and CRC were verified. Direct loading from the actual delivered B code/model ZIP also passed.
- No new cross-machine GitHub Actions CI and no complete second execution of all research tasks were claimed.

## Attachments and storage boundary

Complete current-study evidence attachment:
- Heterogeneous_Risk_DreamRSI_Research_20260925.zip
- 25,416,301 bytes; 1349 members
- SHA-256: 4295d4deb97f95fbf493ee37f9219cbc9650a88eaad5db9d7f56922d8de819fd
- ZIP CRC and all 1348 per-file manifest hashes/sizes verified in a fresh extraction.
- Includes complete new study source, configuration, nested prediction banks, learned meta-models, results, replay/launch histories, tests, failure logs, necessary ancestor source/data/models and fresh-directory rerun commands. This is a research archive, NOT a leaderboard submission ZIP. It contains the necessary subset of the earlier ancestor archive, not a claim of copying every earlier experiment.

Existing B complete source/fitted-model handoff:
- V19B_repro_code_model_20260925.zip
- 5,637,714 bytes; 20 members
- SHA-256: bdc541d1be2a0fc86643560c09ed299358beaaf20cf51be85ef9bf10b0f16828
- ZIP CRC and all 19 manifest files verified. Includes exact original submission, complete train/predict/verify code, ancestor code, four official CSV files and fitted model.

Original V19B submission SHA-256: ad8c5295e68ae55b5b00ae7d908209abb49429249cd635b63a672dc5ad27ad38
Original V19B result.csv SHA-256: 259b4044c9fe93c1552ea3bc6d3c9482533ffefaf015ecb2168e18fc27452c27

This GitHub directory stores the report/status and artifact fingerprints, NOT the complete binary attachments. For full replay use the named attachments and their README. The decision source is results/DECISION.json.

## Primary method references

- Dream-RSI authors: https://dream-rsi.com/
- RRSI official implementation: https://github.com/google-research/rrsi
- scikit-learn StackingRegressor: https://scikit-learn.org/1.3/modules/generated/sklearn.ensemble.StackingRegressor.html
- Cawley and Talbot (2010): https://www.jmlr.org/beta/papers/v11/cawley10a.html

These references support method background only. All experiment numbers above come from the attached saved computations.
