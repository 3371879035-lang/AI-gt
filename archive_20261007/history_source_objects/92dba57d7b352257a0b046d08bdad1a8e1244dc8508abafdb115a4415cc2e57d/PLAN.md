# 2026-09-19 optimization

Objective: improve official preliminary score from 83.3635 toward 100, with 90 an intermediate target. No official score will be claimed from local validation.

Preserve original artifacts. Use a separate local environment and result directories. No automatic upload, GPU rental, external data, future inputs or leaderboard label inference.

1. Reproduce saved-model predictions and original tests.
2. Add causal event age, process dynamics, lagged burden, opening-cycle features; test future perturbation invariance before experiments.
3. Compare original CatBoost rate model with richer direct/rate CatBoost, LightGBM, and complementary regularized models on chronological monthly splits.
4. Save sample predictions, metrics, error segments, configurations and data hashes. All historical months are development evidence, not a new blind holdout.
5. Retain improvements only with cross-month evidence; verify any final candidate by model reload and exact output comparison. Report remaining gap explicitly.
