# R25b feedback read before R26

All six repaired jobs completed. Strict reconstructed-baseline differences are
2.84e-14; no tolerance was loosened. Root inspected the actual inner curves,
fitted errors, matched-parent deltas, and updated policy before this decision.

Pooled scores on the same 1377 development rows:

| Pipeline | Score | Delta from complete local baseline |
|---|---:|---:|
| Historical complete baseline | 96.286387 | 0 |
| Full-rank final-residual correction | 96.222822 | -0.063565 |
| Rank-one final-residual correction | 96.229611 | -0.056777 |
| Output-midpoint Attention consistency | 96.124838 | -0.161549 |

Rank one beats full rank by 0.000411/0.013240 per fold, but both corrections lose
to the strong reference in both folds. Residual correlation did not establish
predictability. Also the rank projection changes the intercept, so this variant
does not isolate only a shared feature-dependent direction. No ridge/rank/seed
sweep follows; fixed pipeline seeds make outer seed relabeling no replication.

Attention loses to its exact R24 parent by 0.101468/0.161344. Fitted Time WMAPE
increases from 0.031633/0.034419 to 0.044849/0.044958. Its constraint is active;
inner curves level off with both fit and stop losses above the parent. Reduced
train/validation gap therefore does not indicate improved prediction here.
The diagnosis is a failed output-linearity assumption, not proof that all
regularization or all Attention fails.

R26 contains two new training-mechanism siblings of the exact R24 parent:

1. Preserve fitting-only scalar Product teacher curvature at the same-spout
   neighbor midpoints, instead of requiring zero curvature. Each inner/final
   teacher fits only that stage's fitting rows for a fixed 300 epochs. Teacher
   predictions are a nonlinear prior, not new target labels. Fixed weight one;
   no outer-selected teacher epoch or weight. This tests whether the wrong
   target, rather than the idea of a local constraint, caused underfitting.
2. Constrain only Attention routing probabilities at those midpoints via
   Jensen-Shannon divergence to detached mean endpoint routing. Keep output
   MAE and nonlinear value functions free. This tests the more specific
   routing-stability assumption instead of output linearity.

Same features, width/depth, parent seed, historical parent, deployment weights
and local strong reference remain fixed. Negative R25 outcomes motivate these
hypotheses; they are not renamed novel mathematical model families. A failure
against the R24 parent and strong reference stops these specific constraints.
Any positive branch needs a matched additional-seed check before promotion.

Actual feedback changes dev0's relation policy to pivot after two unproductive
rounds and increases protected slots from one to two. dev1 retains one slot.
R26 admission uses these updated states and history including R25b. The
finite-menu replay has not validated a better general search policy.

Both folds are reused development. Their training sets overlap 688 rows and
each contains all the other's validation rows. Joint diagnosis and adaptive
selection therefore invalidate any claim of globally untouched confirmation,
despite each model's proper fit/query isolation. No official score is a reward.
