# V6 search — fixed local leaderboard and aggressive exploration

Date: 2026-09-23.

No V6 submission is frozen yet. This directory records the evaluator calibration and pruned branches after official V4/V5 negative results.

## 1. Fixed IID Local Board

Twelve deterministic IID holdouts were created. Each holdout contains exactly 322 rows, matching the round-2 hidden-test sample count. Every V2/V3/V4/V5 recipe was retrained from scratch on the same train/holdout partitions with the frozen 3-seed recipes.

Local mean ranking:

1. V4 = 96.309578
2. V5 = 96.290927
3. V3 = 96.289436
4. V2 = 96.257173

Actual online ranking:

1. V3 = 96.3723
2. V5 = 96.3690
3. V4 = 96.3619
4. V2 = 96.3589

Spearman correlation between the four local mean scores and online scores is only about 0.2.

Most important counterexample: V4 is locally +0.020142 score versus V3 on average, wins 10/12-ish IID splits (win-rate 0.8333), and even has a positive nominal 95% lower confidence bound (+0.011091), but is **-0.0104 online**.

Conclusion: local WMAPE is useful for rejecting clearly weak models, but 0.01–0.03 local-score differences are not reliable enough to rank leaderboard-level candidates.

## 2. New submission policy

- Local exploration can be aggressive.
- Official submission must be conservative.
- Do not spend an official attempt on a candidate whose only evidence is a +0.01–0.03 local gain.
- Prefer a genuinely new mechanism with a local effect materially larger than the observed ranking noise.
- V3 (96.3723) remains the production anchor.

## 3. Branches screened after evaluator calibration

Pruned or deprioritized:
- Ordered CatBoost boosting for V3 Time.
- Separate model per spout for full V3 Time family.
- Cross-fitted spline-main residual targets.
- Box-Cox target transformation across the full V3 Time pipeline.
- Reverse stack: CatBoost first, OOF spline residual calibration second.
- One-dimensional OOF calibration (affine/spline/isotonic).
- Local kNN OOF-residual correction (only tiny gains).
- Transductive spline/scaler fitting on unlabeled holdout features.
- Ordinary LightGBM/XGBoost/ExtraTrees/RandomForest/HistGB families.
- LightGBM linear-tree.
- RBF/kernel and polynomial/symbolic feature libraries.
- Small from-scratch TabM-like BatchEnsemble screen.
- Broad hyperparameter ensembles (Time was worse; Iron gain was only a few thousandths of score).
- Feature-jitter augmentation.

Still interesting but **not yet submission-ready**:
- Iron latent decomposition: log(Iron) - c*log(Time), using V3 Time to reconstruct Iron.
- Joint normalized-log MultiRMSE / joint residual modeling: some splits show meaningful Iron gains, but not all.

## 4. 97-point target

Under the official score formula, score 97.0 means average WMAPE = 3.0000%.

- Current V3 average WMAPE = 3.6277%.
- Current observed leaderboard 96.4470 corresponds to average WMAPE = 3.5530%.
- Going from 96.4470 to 97.0 therefore requires about a 15.6% relative reduction in remaining average WMAPE.
- Going from V3 96.3723 to 97.0 requires about a 17.3% relative reduction.

This is a major target. It cannot be justified by ordinary hyperparameter tuning; a substantial structural improvement would be needed.

## 5. Search posture

Dream-RSI remains greedy in local exploration, while RRSI treats V4/V5 as falsified online evidence. Search should favor new target decompositions, multi-target structure, genuinely different inductive biases, or other mechanisms capable of producing >0.05 local-score improvements before another official submission is considered.
