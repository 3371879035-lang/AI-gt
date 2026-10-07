# Dream proposal: two-view process-state co-training around the frozen W07 parent

**Status:** `PROPOSAL_ONLY_NOT_RUN`  
**Date:** 2026-10-05 (Asia/Shanghai)  
**Purpose:** one new, testable CPU mechanism. This file does not authorize a ZIP or a submission.

## What the latest evidence says

The newest result is not an old candidate in disguise:

* `D:\AI+钢铁4\research\overnight_cpu_20261005\dev0_RESULT.json` is a one-fold W07/V20Y/tree convex stack and is negative on both targets. `REFLECTION_STACK_STOP.json` correctly stops it after dev0; it is not a candidate.
* In `D:\AI+钢铁4\research\dual_oof5_v1`, generic output residuals, affine/log calibration, state offsets, unsupervised cluster offsets, disagreement/expert gates, covariate weighting, and the V20Y/tree stack fail the three-fold dual gate.
* `D:\AI+钢铁3\research\cross_project_diagnosis_20261004\gami_pair_outer_v1\ANCHORED_DUAL_PAIR_RESULTS.json` is also a negative W07-anchored interaction residual (mean gain iron `-0.0009946`, time `-0.0013286`). The superficially positive GAMI P/C result is relative to a weaker `M` model and cannot be transferred to W07.
* The remaining defensible gap is an unobserved process state shared by the two targets. The failed tests did not learn such a state from **two independent physical views and their disagreement**; they either fitted a one-view output correction or used fixed clusters/experts.

The proposal below therefore does not reuse GAMI P/C as a residual head, does not repeat the failed log-level network, and does not blend the old experts. It estimates a train-only cross-view state, then allows a tightly constrained, parent-relative decoder to use that state.

## Frozen hypothesis

The furnace inputs contain two partially independent views of the same latent process condition:

* **material/energy view A:** `air_volume`, `oxygen`, `coal_rate`, `coke_rate`, `fuel_rate`, `gas_rate`, `consumption`, `all_quality`, `pig`;
* **pressure/thermal view B:** `cold_air_press`, `hot_air_press`, `furnace_top_press`, `upper_press_diff`, `lower_press_diff`, `total_press_diff`, `air_press_ratio`, `furnace_top_temp_avg`, `hot_air_temp`, `air_speed`, `furnace_throat_temp`.

W07 already models their stable marginal effects. A missing state should appear as a **cross-view agreement/disagreement coordinate**, not as a stable single-column residual correlation. If it is real, the same state should move iron and time through a shared latent rule. If it is noise, the inner gate will reject it and no ZIP will be produced.

## Exact algorithm

1. **Outer contract.** Use exactly `dev0`, `dev1`, and `dev2` from the W07 capsule. The parent predictions remain frozen. Every worker receives only outer-train `X,y`, outer-valid `X`, fold indices, and parent predictions. Valid labels are held by a separate scorer and are attached only after predictions are sealed.

2. **View preprocessing.** For each outer fold, fit mean and scale for A and B on outer-train rows only. `spout_no` is excluded from the continuous views and is retained as a two-category indicator in the decoder. No test, query, official score, or historical prediction is used to fit these statistics.

3. **Cross-view state (unsupervised and fixed).** On the outer-train features only, compute rank-2 whitened CCA between A and B with deterministic SVD sign convention (largest absolute loading positive). Keep the two paired scores `z_A` and `z_B` and the two disagreement coordinates `d = z_A-z_B`. Rank, whitening epsilon (`1e-6`), and sign rule are fixed; there is no rank or regularization sweep. This stage uses `X` only and therefore cannot see labels or test truth.

4. **Nested supervised decoder.** Split each outer-train set into fixed five inner folds (`KFold(shuffle=True, random_state=260927)`). For each inner split, recompute CCA on inner-train rows, produce held inner `z_A,z_B,d`, and fit a single two-output ridge decoder (fixed `lambda=1.0`) for the parent-relative coordinates

   ```text
   u = log(parent_time)
   v = log(parent_iron) - 0.35*log(parent_time)
   du = log(y_time) - u
   dv = [log(y_iron)-0.35*log(y_time)] - v
   ```

   **Parent row exclusion is nested too.** The existing outer-train `train_oof` capsule must not be reused inside an inner gate if any parent fit behind it included the current held inner labels. Recover the exact W07 source/recipe, generate training residual parents with a fixed three-way sub-inner crossfit confined to the inner-training rows, and fit the same W07 recipe on the complete inner-training rows to predict the held inner rows. If exact same-FIT W07 parent generation cannot be recovered, block this branch rather than substitute a full-data teacher or V20Y variant. For the final outer map, the supplied verified outer-train OOF and outer-valid parent capsule can be used because both exclude the outer validation labels.

   The decoder input is `[z_A, z_B, d, z_A*z_B, spout_onehot]`, with all columns centred on inner-train data and a zero intercept. The product term is the sole cross-view interaction; it is not a free polynomial search. Apply a fixed shrink of `0.25` to the decoder output and force the final correction mean to zero on the inner-training rows.

5. **Positive decode.** For held rows, calculate

   ```text
   time_hat = parent_time * exp(clip(du,-0.025,0.025))
   iron_hat = parent_iron * exp(clip(dv,-0.025,0.025) + 0.35*clip(du,-0.025,0.025))
   ```

   The bound is fixed before running. If more than 1% of an inner or outer fold clips, reject the branch.

6. **Inner decision.** Assemble predictions from all five held inner splits without fitting on held labels. Continue only if every inner fold improves both WMAPEs by at least `1e-5` against the same-fold W07 parent and the mean gain of each target exceeds the matched parent-control standard deviation. A one-target win, or a gain carried only by `d` while the product term is unstable, is a failure.

7. **Outer decision.** After an inner pass, refit CCA and the decoder on each complete outer-training set using the same fixed recipe, seal valid predictions, then let the independent scorer read valid labels. All three outer folds must improve both iron and time by at least `1e-5`; aggregate gains must be positive and larger than matched-control variability. Otherwise stop and preserve evidence.

8. **Full fit.** Only after the three-fold outer gate passes may a full-fit state/decoder be trained on all official training rows and applied to the 322 unlabeled test rows. A ZIP is a later, separately audited action and is not created by this proposal.

## Why this is a genuinely different test

* It does not replace W07 with a small from-scratch predictor, as the physical-basis branch did.
* It does not fit a raw-feature residual, GAMI pair residual, affine calibration, fixed state offset, covariate-shift weight, expert gate, or old-model blend. The only learned correction input is a predeclared, label-free cross-view state and one fixed cross-view product.
* It does not reuse the already-negative GAMI `ANCHORED_DUAL_PAIR` branch. That branch fit pair banks directly to W07-relative physical residuals; this branch first creates an unsupervised two-view state, then applies a zero-mean fixed-shrink decoder.
* It directly tests the remaining missing-state hypothesis identified in the 10/4 reflection while keeping the strong parent and synchronized dual-target contract.

## Compliance and audit boundaries

Only official labelled training rows, their fold splits, and unlabeled feature vectors are allowed. No official score, historical test prediction, query/outer truth, test labels, external data, external pretrained weight, online inference, RL, or future information may enter CCA, decoder fitting, checkpoint choice, or calibration. The outer labels are read only after prediction sealing by an independent scorer. Save source/data hashes, CCA means/scales/loadings, model/optimizer/RNG/sampler state, and prediction hashes for every fold.

## Stop conditions

Stop without a ZIP if any of these occurs:

* any inner or outer fold fails either target gate;
* CCA statistics were fitted outside the worker's allowed training rows, or valid labels are visible to a worker before sealing;
* the state is non-finite, positivity fails, or clipping exceeds 1% of a fold;
* the correction improves time while iron is flat/worse, or the sign of the two-view product changes across folds;
* exact CCA sign convention, state restoration, source hash, or data hash cannot be reproduced;
* passing would require changing rank, epsilon, shrink, clip, lambda, seed, width, or updates.

Failure is a valid research result and must not be converted into a submission. A pass is local evidence only; an official score remains unknown until a human chooses to submit.
