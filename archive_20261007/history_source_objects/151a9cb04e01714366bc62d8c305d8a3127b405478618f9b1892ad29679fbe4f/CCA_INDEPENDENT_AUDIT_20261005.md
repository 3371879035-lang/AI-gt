# Independent CCA proposal audit — 2026-10-05

Status: REVISE_BEFORE_ADMISSION. No training or candidate ZIP was created by this audit.

## Verified feasibility and data identity

The actual official archive D:\AI+钢铁\复赛_train.zip contains train_features.csv (21 continuous fields) and train_samples.csv (sample_id, spout_no, tap_iron, tap_time_len). Every proposed view A/B field exists; all 2754 feature rows in the existing dataset capsule are finite, spout_no is exactly {1,2}, and capsule IDs equal the official 2754 training IDs. Both target minima are positive, so the proposed log coordinates are defined. A rank-2 CCA plus 2-output ridge is computationally small and feasible on CPU.

The 9-column A covariance is well-conditioned enough for whitening. The 11-column B covariance has a near-zero eigenvalue (rounded to 0 at 8 decimals); the whitening procedure must be explicitly regularized and saved, rather than using an unstable inverse. This is numerical redundancy, not evidence of hidden physical state.

## Blocking issue: nested parent predictions

Actual parent capsule: D:\AI+钢铁4\research\dual_oof5_v1\remote_package\parents_w07\dev0\predictions.npz. It contains train_oof (1376,2), valid_pred (689,2), selection_train_oof (1100,2), and selection_valid_pred (276,2). The accompanying protocol records parent_oof_splits=3 and parent_oof_seed=2026093002. The proposal uses five inner folds with seed 260927.

Reusing this outer-training train_oof in the proposed five-fold decoder evaluation is not strict nested validation: the parent model generating an inner held row prediction was trained on most labels of the new held fold. Moreover, decoder-training OOF parent predictions can carry held-fold labels through their underlying parent training even when folds are aligned. This is a training-label leakage channel inside the inner gate, not test-label leakage.

Required fix: for each inner split, generate held parent predictions from a parent fitted only on inner-training rows; generate decoder-training parent OOF by cross-fitting only within those same inner-training rows. Save membership/source/recipe hashes. The already available selection_train_oof/selection_valid_pred illustrates the correct capsule structure for one split, but cannot be silently relabelled as five-fold nested evidence. Existing outer-valid parent predictions remain valid as same-outer-train controls if their provenance is verified.

## Specification gaps to close before freezing

1. Define whitening exactly (eigendecomposition, epsilon placement, variance denominator, paired SVD sign convention). Flip both paired loadings together; separate signs can manufacture disagreement.
2. Specify z_A*z_B as two paired elementwise products or four cross products; the current text is ambiguous. Specify whether du/dv in decoding are raw, shrunk, or centred values.
3. z_A-z_B is linearly redundant with z_A and z_B. Centre and scale decoder columns using FIT only and save those statistics so fixed lambda=1 has stable meaning. It is a fixed low-rank residual model, not independent evidence for a missing state.
4. Define matched-control variability from an actual predeclared control experiment. The current parent capsule contains deterministic predictions and cannot by itself estimate a meaningful standard deviation or independent noise floor. Do not invent that threshold.
5. The proposal claims outer truth is physically absent; implementation must use restricted worker packets, not the old runner that loads full dataset.npz (which includes all y). Scoring must happen in a separate process after predictions and hashes are sealed.
6. dev0/dev1/dev2 are repeatedly reused development folds. The protocol explicitly says they are NOT pristine holdouts; the original 689 confirmation rows must remain excluded from search/reward. A positive result is local development evidence, not independent confirmation or official score.
7. No optimizer or sampler is used by deterministic closed-form CCA/ridge; save matrices, solver settings, data/source/index hashes, and actual RNG if used. Do not claim nonexistent optimizer state was audited.

## Compliance and scientific interpretation

The proposed inputs and objective can be compliant using only official training labels, train-only preprocessing, and no test/official-score reward, external weights, external data, or online inference. Compliance is conditional on the corrected parent nesting and physical worker/scorer isolation. Current proposal text alone does not prove implementation compliance.

This is a new fixed CCA representation experiment, not model-driven architecture invention, GRPO, RL, or full Dream-RSI. The missing-state hypothesis is unproved. CCA maximizes cross-view correlation; a correlated coordinate can be a redundant observed input and need not predict either residual. If results fail, conclude this fixed CCA/ridge recipe failed; do not claim all shared-state models are excluded.

Admission decision: repair nested parent provenance and the exact solver/decoder/noise-threshold contract first; then independently freeze and run. No candidate ZIP until sealed predictions and the dual-target gate pass.
