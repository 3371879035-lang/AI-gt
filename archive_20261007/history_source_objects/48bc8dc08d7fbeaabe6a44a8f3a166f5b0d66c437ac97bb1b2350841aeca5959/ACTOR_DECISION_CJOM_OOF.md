# Actor decision: strict-inner OOF CJ-OM

The four E235 probes are not evidence that complementarity is absent. They used 13 E235 experts trained on each outer train split and then generated bank features on those same rows. Their held rows were untouched, but the nuisance features used for the residual equation were in-sample.

Admit one finite mechanism: deterministic 4-block cross-fitted member predictions within each outer train split, then a fixed centered disagreement correction with lambda=0.01 and no gating or parameter sweep. Refit the members on all outer-train rows only after the equation is frozen, and evaluate the outer-valid rows once. Any overlap or fallback to the existing in-sample bank vetoes the result.

This follows the cross-fitting/orthogonal-score idea in [Chernozhukov et al.](https://arxiv.org/abs/1608.00060). Jackknife-style leave-one-block-out dispersion is a diagnostic only, without claiming jackknife+ coverage ([Barber et al.](https://arxiv.org/abs/1905.02928)).

No candidate ZIP is authorized by this decision alone. The line stops if all held folds are negative or if the admission cutoff arrives.
