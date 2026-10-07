# Post-V15 Time block search — 2026-09-24

Official current best at the start of this round:
- V15 score: 96.4431
- Iron WMAPE: 0.035552
- Time WMAPE: 0.035587

Because V13/V14/V15 all share the same Time result, the first post-V15 block search attacked Time independently while keeping the V15 Iron lineage untouched.

## Pre-registered proposal families

Each weak learner was blended into the fold-local V10/V15 Time baseline at fixed 15% and 30% weights; no within-fold weight tuning was allowed.

- CatBoost raw-target MAE on TC
- CatBoost raw-target RMSE on TC
- CatBoost log-target MAE on TC
- CatBoost raw-target MAE on all features
- CatBoost log-target RMSE on all features
- HistGradientBoosting absolute-error on TC
- ExtraTrees on TC
- raw-target additive KRR using the existing V10 kernel

Proposal split seed: 2026092407, 5-fold IID.

## Result

No candidate passed proposal.

Best candidate:
- cat_log_MAE_TC_w0.15
- wins: 2/5
- mean total-score gain: -0.000593
- worst gain: -0.007250
- 95% LCB: -0.006453

Other leading candidates were also negative on average. Larger 30% blend weights generally worsened the result further.

Decision: prune the entire first Time-diversity batch. Do not create a V16 from this screen.

Interpretation: the V10/V15 Time block is already a strong ensemble; simply injecting standard tree/absolute-error/raw-target diversity does not improve it. Further Time work should focus on new structural residual representations rather than ordinary model-family substitution.
