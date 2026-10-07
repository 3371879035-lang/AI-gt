# Round24 fresh ratio32 digest

- Timestamp: 2026-09-29 13:46 Asia/Shanghai
- Parent: frozen T2_6seed_ProductTime base6; comparison local held-out dev folds only.
- Fresh training: ratio32 residual expert, seed 260959, fold-local Anchor, minimum-epoch selector patch; selected epochs 85/150/105 (dev0/dev1/dev2), all >=80.
- Diagnostics: train ratio WMAPE .029590/.030359/.030566; outer ratio WMAPE .037822/.037075/.038013.
- Fixed portfolio A (rg12 seeds 260957/260958 + fresh ratio32): exact score deltas +.002462675/+ .000177562/+ .002578070; mean +.001739435, worst +.000177562, all folds positive.
- Fixed portfolio B (A + cached old ratio32 260952): +.004961737/- .000745433/+ .001926636; mean +.002047647, mixed, not promoted.
- Outputs finite and positive; no ZIP, upload, test labels, official score, RL, or post-hoc weighting.
- Full evidence: `round24_fresh_ratio32_portfolio.json`, script and proposal in this directory.
