# Finite conjunctive-rule origin

Primary source: Friedman and Popescu, Predictive learning via rule ensembles
(2008), https://arxiv.org/abs/0811.1679, equations 6/7/10 and section 3.1.
This borrows the Boolean path dictionary and sparse risk refit. It is not
the complete author implementation or a paper reproduction.

Twenty-four FIT-only independently half-sampled trees, fixed depth 3,
minleaf 24 (bounded down only on tiny inputs), feature fraction .75 and
squared-error generators produce leaf or internal path conjunctions.
Repeated-field restrictions intersect into canonical lower-exclusive,
upper-inclusive intervals. Comparisons use the same float32 inputs as
sklearn. Rules remain unnormalized, as in the cited paper; constant rules
merge into the intercept. No query support filter or query normalization.

The generator-coefficient leaf control and joint leaf model use the exact
same tree seed, dictionary and fixed-coefficient starting function. The
joint objective is mean absolute error in FIT mean target units plus .001
times the nonintercept coefficient L1 norm. This penalty and dictionary
budget are fixed before official-data training; no penalty/depth/seed grid.
Both direct targets solve separately, with equal WMAPE scaling. LP uses
HiGHS, one thread, numerical primal/dual and stationarity checks. Original
unit MAE equals the normalized risk times a FIT-only target-unit constant.
Sparse optimization does not guarantee out-of-sample improvement.

Linear Time control uses only raw22, FIT .025/.975 truncation, FIT mean/std
and the same absolute-loss objective. It is separate from the paper's
particular linear normalization. Multi-field-only rules are not claimed
to reconstruct the complete generator or to be ANOVA-pure interactions.

Residual targets are FIT Time minus actual row-excluded same-FIT T2 Time.
T2 is an output offset; Iron stays exact. Direct uses only raw22 and ignores
NaN parent slots. Checkpoints are only zero-parent/median and one completed
solve. Own inner chooses one, then freezes before blind refit; fixed mode
never unpacks selection. A 1e-6 output floor is counted. Saved model includes
the private fitted rules and coefficients. No external data or weights.

Development folds were reused, original 689 confirmation remains sealed,
official scores are metadata only. Finite Bayesian ordering of remaining
known mechanisms is not unrestricted self-research or learned stopping.

Protected actual T2/forest, paired leaf fixed/joint and independent raw22 dual. Actual ownfold feedback orders three unseen path/interaction/linear branches.
