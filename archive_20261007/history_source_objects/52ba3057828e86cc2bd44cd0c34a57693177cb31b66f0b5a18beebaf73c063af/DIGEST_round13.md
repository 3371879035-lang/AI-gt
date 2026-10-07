# Round13 — bivariate pair interaction seed confirmation

- Parent: frozen T2_6seed_ProductTime / base6.
- Comparison boundary: local exact held-out development-fold Time WMAPE deltas versus the base6 parent on dev0/dev1/dev2. Official scores and test labels were not used or inferred.
- Recipe: frozen additive backbone and BASE/P0 pair names; depth=2; only `interaction_kind=bivariate` and width (12,20) changed; fresh seeds 260941/260942.
- Fits: 12/12 cached or completed successfully; all predictions finite and positive; 0 failures.

Results (local exact score delta versus base6; positive is better):

| Candidate | dev0 | dev1 | dev2 | Mean | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| base6 + bivariate width 12 | +0.000455 | -0.008047 | -0.008538 | -0.005377 | reject |
| base6 + bivariate width 20 | +0.004536 | -0.003436 | -0.013814 | -0.004238 | reject |

Neither candidate is positive on all folds; neither is promotable or packaged. No ZIP, upload, RL, paid API, or cloud GPU was used.
