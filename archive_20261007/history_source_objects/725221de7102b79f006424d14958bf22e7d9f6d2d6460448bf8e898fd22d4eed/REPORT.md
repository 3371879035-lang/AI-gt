# Post-V16 Dream-RSI × RRSI greedy search — 2026-09-24

## Decision

**No V17 is released. No new competition prediction is submitted.** Official best remains V16_pressure_cross_target: score 96.4618, Iron WMAPE 0.035393, Time WMAPE 0.035371. CURRENT_BEST.json is unchanged.

## Executed work

Four worker processes, one numerical/model thread each.

- 832 distinct candidate configurations actually fitted: 748 ordinary model recipes and 84 nested residual/meta-model recipes.
- 3,444 unique candidate/fold fitting tasks, excluding cache hits and mixture-only rescoring.
- 70 complete V16 baseline pipeline fits, counted separately; 30 additional small ancestor fits are also excluded from candidate counts.
- 124 weight-optimization tasks: 24 exploratory global fits and 100 corrected nested fits.

Breakdown of candidate/fold tasks: 1,952 ordinary fits on old partitions; 232 nested meta fits on old partitions; 300 ordinary and 60 meta fits on new outer partitions; 900 inner component fits for the corrected nested weight audit.

Configuration families: 474 difference/derivative-penalty spline recipes; 48 additive RBF/Matérn/rational-quadratic kernels; 24 multi-output neural networks; 18 spline-plus-tree residual models; 40 training-only adaptive smoothing recipes; 60 robust spline recipes; 60 PLS/PCA projection recipes; 24 sparse-interaction recipes; 84 nested meta-residual recipes. Adaptive smoothing is a mixed-model-inspired approximation, not a complete mgcv REML implementation.

## Dream-RSI adaptation and limitations

Six scheduling policies were replayed across twelve randomized orderings of already observed first-round outcomes. The deployed breadth-preserving policy used epsilon=0.5. Launch-time known history and completion events are retained.

All 240 second-round pool configurations ultimately ran. The policy changed execution order; this run does not establish a total compute saving or a causal advantage over exhaustive search. These are engineering adaptations of Dream-RSI/RRSI, not executions of their complete original agent frameworks.

## Critical evaluation correction

A globally fitted affine ensemble appeared to gain +0.019318 and +0.015509 on two repartitioned five-fold evaluations. Those coefficients had already been optimized on historical OOF labels from the whole training set, including rows later placed in outer validation. Refitting base models and reshuffling data did not remove that information path.

**Those scores are INELIGIBLE_POST_SELECTION_DIAGNOSTICS and cannot promote a version.** The diagnostic verifier has been disabled for promotion; its previous source is retained as non-executable text. This was an evaluation error found during the study, not a valid discovery to ship.

The corrected procedure regenerates three-fold OOF predictions within each outer training set, ranks components and fits coefficients there, then predicts the outer validation set. The coefficient-fitting row IDs, outer validation IDs and inner training IDs have been checked for disjointness and exact coverage. Primitive configuration selection still uses historical evidence, so this is not a claim that all prior adaptive search has been fully nested.

To avoid an additional nesting level, the corrected stacking pool excludes six meta-residual components and retains 30 ordinary components. Therefore the diagnostic and corrected numbers are not a single-factor causal comparison of identical model pools. The exclusion of the original scores follows from their data flow regardless of their numerical size.

## Verified final results

All numbers are LOCAL mean total-score differences versus the same fold-local V16. Both partitions reuse the same 2,754 historical observations, not independent new datasets.

| Procedure | Partition 2026092459 | Partition 2026092461 | Positive folds |
|---|---:|---:|---:|
| Fixed square-root target / derived-feature spline control | +0.005686 | +0.003714 | 7/10 |
| Nested convex ensemble, fixed 50% shrink | +0.003370 | +0.000200 | 6/10 |
| Nested affine ensemble, L1 budget 1.5 | -0.007923 | -0.011611 | 2/10 |
| Nested affine ensemble, L1 budget 3.0 | -0.016740 | -0.019766 | 0/10 |

All ten predeclared nested ensemble procedures fail the promotion gate. Two fixed recipe controls also fail the practical mean-gain requirement. The gate requires mean gain >=0.01 in both partitions, at least 8/10 positive folds, worst fold >=-0.01, and a positive conditional uncertainty diagnostic. No procedure passes.

The row-ID resampling diagnostic keeps each observation's repeated-partition losses together and adjusts only over these ten presets. It does not include retraining variation, training-induced dependence or all historical adaptive selection. It is not a calibrated generalization guarantee. The practical mean-gain floor already rejects all candidates.

## Verification

- Frozen V16 model-load prediction rechecked against the exact official reference, max difference about 1.0e-10.
- Final scores independently recomputed from saved sample-level predictions and matched to logs.
- 20 tests passed, including a regression test rejecting outer-label overlap.
- One sparse-regression finite-iteration convergence warning remains in the test log; additional exploration warnings are retained. Completion is not a claim that every solver fully converged.
- No official leaderboard submission, no final model release and no current-best pointer change.

## Complete evidence archive

Conversation attachment: `Post_V16_DreamRSI_RRSI_Research_20260924.zip`

- Bytes: 55,922,946
- Members: 4,613
- SHA-256: `17b2ddfb05da7b2cf2371650602e48beddf5f90ccdc65ff3c5d3dc43582c6a6a`
- ZIP CRC verified; 4,612 per-file sizes and SHA-256 values verified.

The attachment contains the complete research source, dependency pins, all configurations, frozen ancestor source/model references, training data, fold indices, raw predictions, scheduler traces, excluded diagnostics, tests, the final decision and a file manifest. It is a research archive, NOT a competition submission ZIP.

This GitHub directory stores this report and the standalone provenance-checking source. It does not contain the full 55.9 MB binary evidence archive. For complete experiment replay, use the attachment and its README. For reproducing the official best, continue to use the existing V16 final_repro directory.

The only valid decision file inside the archive is `results/DECISION.json`. Do not select a successor from `final_audit_rows.csv`, which includes explicitly disqualified global-weight scores.

## Primary method references

- Dream-RSI author project: https://dream-rsi.com/
- RRSI official implementation: https://github.com/google-research/rrsi
- scikit-learn nested versus non-nested CV: https://scikit-learn.org/1.5/auto_examples/model_selection/plot_nested_cross_validation_iris.html

These references establish method background. The numerical counts and scores above come from this run's saved local computations.
