# R05 development-only diagnostic and realized-history replay

This audit reads only official training tables and dev0/dev1/dev2 completed predictions. It does not evaluate historical confirmation predictions, competition test features, test labels, or leaderboard feedback. All numerical findings below reuse the same development labels and are diagnostic hypotheses, not independent confirmation. No model was trained in this folder.

Reproduce with `D:\python\python.exe work/structural_dream_20260927_r05_diagnostics/audit.py` from the duration-ordinal worktree.

## What is limiting the current direction

The current two-seed ProductAugmented reference has Time MAE 4.705557 minutes over 2065 development rows. Joint augmented Attention changes predictions by an average absolute 0.474399 minutes, but Time MAE becomes 4.710184 minutes (score delta -0.001808). The correction-to-reference-residual correlation is only 0.050242. This is a weak correction signal; larger changes do not imply larger useful corrections.

A matched component audit explains why adding more Attention capacity is unpromising without changing what it learns:

| Frozen-main architecture | Main-only Time MAE | With Attention Time MAE | Attention score contribution | Mean absolute Attention correction |
|---|---:|---:|---:|---:|
| Original product | 4.740467 | 4.713724 | +0.010449 | 0.488312 min |
| Product plus coordinates | 4.707997 | 4.710641 | -0.001033 | 0.125183 min |

The original Attention correction correlates 0.544744 with the change made by the augmented main model. Attention's correlation with the remaining main-model residual falls from +0.072556 to -0.015825. This supports partial redundancy between these mechanisms. It is not a proof that all Attention designs are exhausted. Joint model minus warmup snapshot includes changes to the main model, so that difference is not mislabeled an isolated Attention contribution.

Matched two-seed factorial controls show small mechanism gains from coordinate augmentation: +0.001204 under frozen main, +0.002057 under joint training. Joint versus frozen augmented main differs by only +0.000179. Both comparisons are different from beating the current ProductAugmented champion, which none of these configurations does on pooled development data.

## Overfit / stopping evidence

The complement graph expands 6 directed off-diagonal edges to 84. Its dev2 seed 260928 chooses 42 post-warmup epochs: full-training Time WMAPE 0.031013, outer-development WMAPE 0.040296. The same-seed original sparse augmented frozen model chooses 8 epochs: train 0.035853, outer 0.037668. The complement inner curve reaches fit loss 0.027329 and stop loss 0.039376 at its last epoch. This is clear evidence that the extra graph learns training-specific corrections despite inner stopping; it does not justify simply increasing width/depth.

Selected post-warmup epochs vary materially across the two seeds and three development folds:

- product frozen: 70, 56, 23, 50, 64, 29
- augmented frozen: 18, 0, 31, 43, 26, 8
- product joint: 67, 57, 19, 49, 57, 33
- augmented joint: 32, 21, 33, 54, 61, 35

Existing seeds change both initialization and internal splitting, so this observation alone does not attribute all variation to the split. The next experiment must isolate that distinction.

## Feature and target audit

`DIAGNOSTICS.json` contains all ten currently selected feature slices, spout values, and diagnostic duration quartiles. Quartile edges are derived only from each outer training set. Candidate gain signs generally reverse across folds; no stable positive feature slice was found that justifies hard-coding a new gate. Duration quartiles use true development targets only for diagnosis and cannot define a deployment gate.

## Realized-menu replay

Existing `work/overnight_dream_20260927/policy_replay.py` is a causal simulator over completed fixed-menu nodes. It reveals the selected node's recorded score only after charging its measured worker-seconds. It cannot predict outcomes for untried architectures.

The audit imports 30 actual r04 candidate jobs (24 factorial plus 6 complement; the duplicate declared-graph controls are not counted twice) in six separate fold/seed groups. It runs the existing four policies at 30, 60, and 120 worker-second budgets. Only recorded development scores and runtimes are used.

Literal parent IDs are not all valid discovery ancestry: 12 nodes name a mechanism control frozen in the same batch before that control completed; another 6 complement nodes refer to omitted duplicate declared controls. `LINEAGE_AUDIT.json` preserves these exclusions. Flat-menu replay therefore stores `mechanism_control_not_historical_parent` and sets causal parents null; it does not fabricate feedback-driven ancestry.

All four policies produce the same selected order in all six groups and all three budgets. The public family label is uniformly `additive_neural`, and there is no valid realized parent chain in this flat factorial menu. Therefore this replay does not demonstrate a superior controller or autonomous policy evolution. It accurately shows that the present history representation gives these policies no meaningful distinction. Future search records should carry predeclared structural branch taxonomy and actual feedback-completion/proposal dependencies; new outcomes must still come from real experiments.

## Proposed next experiments (not run by this audit)

1. Change the information Attention can represent, using explicit product tokens and a matched graph/control, rather than connecting every remaining pair.
2. Test optimizer-state continuation and slower main updates against the identical resetting control, separating unnecessary main-model drift from Attention learning.
3. Test stopping robustness: the same r04 augmented joint architecture selects its epoch using the median of three predeclared inner-split results, while keeping each expert's model RNG fixed; perform one fresh full refit at that median epoch. Compare with the matched single-stop model. Do not choose the best partition or use outer validation to select epochs. This tests whether stopping noise matters; it is not yet evidence of a score improvement.

Do not force an additional architecture solely to increase parallel branch count: these data do not support an honest new feature gate or a generic repeat of earlier tensor/spline sweeps.

Artifacts: `DIAGNOSTICS.json`, `REPLAY_RECORDS.json`, `REPLAY.json`, `LINEAGE_AUDIT.json`, and `INPUT_HASHES.json`.
