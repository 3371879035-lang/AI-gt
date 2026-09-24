# Mechanism-space Dream-RSI / RRSI continuation — 2026-09-24

## Decision

NO PROMOTION. Official best remains V16_pressure_cross_target, score 96.4618, Iron WMAPE 0.035393, Time WMAPE 0.035371. No new competition predictions or official submission were made. CURRENT_BEST.json is unchanged.

All tested historical five-fold critic means are below +0.01 total-score points. The maximum mean over all tested critic mappings is only +0.003398. The two predeclared new final partitions (260924301, 260924307) were not opened; they must not be described as passed or failed.

## Actually executed

- 177 canonical parameter recipes, after identifying 5 metadata-only duplicate recipe entries among 182 executed candidate entries.
- 534 candidate/fold fitting tasks, excluding cache hits, mixture rescoring, policy replays and reproduction repeats.
- 42 outer fits of a training-internal symbolic residual learner: 5,148 expression proposals, 4,800 evaluated expressions and 14,400 inner univariate shape fits. These are across-fold counts, not 4,800 unique independent models.
- 4 existing research components repeated for train/save/load verification, counted separately.
- 1 full historical V16 baseline cold-rebuilt, counted separately.
- Four worker processes, one numerical/model thread per worker.

Canonical recipe families: 32 mechanism-coordinate, 24 operating-region modulation, 16 symbolic residual, 51 learned-projection, 20 fixed projection-ensemble, 16 row-resampled branch, and 18 partial shape-constraint recipes.

## What was autonomous

Inside each outer training set, a numerical expression-tree learner generated, evaluated, selected and mutated combinations of arithmetic, protected division and elementary nonlinear operations. All expression selection and fitted transformations stayed within the outer fitting rows. Iron expression fitness uses a log-MAE latent proxy; external candidate comparisons use the competition WMAPE formula.

History replay compared 16 scheduling rules over 12 randomized runs each: 192 replay simulations on already observed outcomes. The selected rule had epsilon=1.0, i.e. uniform exploration. This does NOT establish an advantage of history-greedy allocation; the UCB parameters have no effect when epsilon=1.0. The deployed rule ran 48 of 98 descendant proposal entries, leaving 50 unknown. Launch/completion histories were checked for future-result contamination.

The assistant authored the grammar, model classes and research proposals. No external LLM autonomously rewrote arbitrary code, no backbone weights were self-modified, and the complete official Dream-RSI/RRSI implementations were not run.

## Same-recipe, same-map comparisons

All gains below are LOCAL total-score differences versus the matching fold-local V16, using the same historical 2,754 rows.

| Fixed candidate/map | Two-fold screen mean | Five-fold critic mean | Critic wins |
|---|---:|---:|---:|
| Fuel coordinates, time propagation 25% | +0.003664 | -0.004708 | 1/5 |
| All-feature learned projection, Time 25% | +0.007221 | -0.009756 | 0/5 |
| Fuel learned projection, time propagation 25% | +0.008954 | +0.002307 | 3/5 |
| 32-resample joint branch, latent blend 50% | +0.001652 | +0.003228 | 3/5 |
| Partial shape-constraint delta, propagation 50% | +0.001729 | +0.001370 | 3/5 |

Physical quotient/composition hypotheses were tested, not established. Deterministic transformations do not add new sensor information. Partial shape constraints apply only to main effects, not the complete predictor with unconstrained interactions. New train-internal expression search did not produce sufficient outer-fold gains. The cause of stagnation is not established; this run does not prove a noise ceiling or the attainability/unattainability of 97.

## Verification

- 18 tests passed, both in the workspace and in a fresh extraction of the delivered archive.
- 7,876 score rows independently recomposed and recomputed: max score discrepancy 2.8422e-14.
- Expression inner/outer row isolation and OOF coverage, bootstrap row provenance, and replay history checked.
- Four real fold-local components repeated with 0.0 max prediction difference and 0.0 save/load difference. They are research components, not final full-data models.
- One complete historical V16 fold cold-rebuilt: max V16 difference 1.1142e-11.
- Frozen official V16 model-load reference check: max difference about 1.12e-10.
- Delta-route positive/finite-output validation was strengthened after a regression test found an early-return gap. All previous saved predictions pass the corrected common check; numerical formulas are unchanged.
- No new-model cross-machine CI and no full second execution of all 534 tasks were claimed.

## Full reproducible evidence attachment

File: Mechanism_DreamRSI_RRSI_Research_20260924.zip
Bytes: 32502273
Members: 1274
SHA-256: 28a9c88df83fa12494e0e86a8cdbafc874459d8db859014ea657fb1e3553f0b0

ZIP CRC and all 1,273 per-file hashes/sizes were verified. The attachment contains source, configurations, official training data, required historical fold caches, parent source/model, raw predictions, expression traces, scheduler traces, tests, four research components, and replay/retraining instructions. It is NOT a competition submission ZIP.

This repository directory stores the report/fingerprint, not the complete 32.5 MB evidence archive. For reproducing the current official champion, use the existing V16 final_repro directory. For replaying this research, use the named attachment. The decision source inside it is results/DECISION.json.

## Primary method context

- https://dream-rsi.com/ — replay support is restricted to realized discovery history.
- https://github.com/google-research/rrsi — open edit space, regularized proposal and selection trajectory.
- Pya & Wood, Shape constrained additive models, Statistics and Computing 25 (2015), DOI 10.1007/s11222-013-9448-7 — background for partial main-effect constraints, not a claim of executing the full SCAM/GCV method.

Method references do not source this run's numbers; the numbers come from the archived computations. Repartitioning historical samples does not remove history-wide adaptive selection. No calibrated generalization guarantee or controlled Dream-RSI/RRSI superiority is claimed.
