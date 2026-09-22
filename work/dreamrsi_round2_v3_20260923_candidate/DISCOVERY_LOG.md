# V3 discovery log (frozen before leaderboard submission)

This log records the branch decisions that led from official V2 (96.3589) to the V3 time-surface candidate.

1. **Distribution-shift branch rejected.** Train-vs-test adversarial validation was ~random, so no meaningful covariate-shift shortcut was retained.
2. **Low-dimensional generator branch confirmed.** V2's online gain established that the synthetic targets are better modeled with compact feature subsets than all 22 fields.
3. **Broad 2D tensor-spline branch was informative but too high-variance.** It showed interactions matter but overfit when all pairs were included.
4. **Residual archaeology isolated `coal_rate × all_quality` for time.** The pair repeatedly improved the time main function and, unlike many other pairs, retained gains after the residual learner was reattached.
5. **Simple product/ratio hypotheses were rejected.** A 1D transform of `coal_rate * all_quality` could not reproduce the gain; the signal behaves like a genuine 2D nonlinear surface.
6. **Surface resolution search:** 6 quantile knots + Ridge alpha 100 consistently beat the earlier 4-knot surface.
7. **Residual learner simplified after strengthening the main function.** Time residual CatBoost depth 2 / 1800 / lr .025 / L2 20 beat the prior depth-3 residual family across multiple independent validation worlds.
8. **Iron changes rolled back.** Several locally promising iron modifications failed the final full-pipeline protection splits. Final V3 therefore inherits V2 iron exactly.
9. **Final freeze:** only the time branch changes; V2 iron remains bitwise prediction-identical.

Key final protection evidence is summarized in `README.md` and `experiment_report.json`.
