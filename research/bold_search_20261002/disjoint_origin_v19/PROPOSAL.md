# Disjoint rule generation and sparse estimation

V18's identical dictionary global refit raised FIT and hurt inner selection
on all three folds, while its LP certificate was valid. This motivates a
changed supervision mechanism, not a proven causal explanation.

Friedman/Popescu rule ensembles: https://arxiv.org/abs/0811.1679 eq6/7/10.
Wager/Athey double-sample principle and Definition2:
https://arxiv.org/abs/1510.04342. We borrow label-role separation. Their
consistency/asymptotic inference theorems do not apply to this global sparse
head/T2 pipeline as implemented here.

A fixed random FIT split produces A and E. Twenty-four half-sampled depth3
trees per direction use raw official targets in A, never T2 residuals or
target-unit normalization. Rules/support use raw22 FIT features. Two roles
swap; the two fitted functions are averaged. Generator roles cover all FIT.

Each coefficient estimator uses exactly floor(n/2) unique rows. For odd n,
one row in the larger role is generator-only and not a coefficient-training
label, explicitly recorded. This keeps self/disjoint paired estimation
budgets identical; no claim that every FIT label optimizes a coefficient.
Role assignment covers all FIT and no query IDs. Target means are full-FIT
constants used only after generator target construction; they do not choose
dictionary thresholds. They are not a theoretical independence claim.

Self-estimation and disjoint-estimation models use identical A dictionaries,
identical capacities and identical L1 absolute-risk objectives. The local
leaf-response control uses the same disjoint roles and E labels as the
global sparse head. Per-tree E leaf medians use ancestor backoff selected
only from E feature coverage. Global coefficients use the reused checked
V18 LP with fixed .001 penalty. No tree/lambda/depth/seed search.

Time residuals use row-excluded same-FIT T2 only as output offset; Iron exact.
Direct dual reads raw22 only, including NaN parent sentinel tests. Checkpoints
are initial parent/median and a completed full solve. Owninner selects only
these, then blind outer refit fixes the choice and physically excludes query
truth. Fixed ignores selection completely. Floor1e-6 is counted.

Saved private models include rules, fitted coefficients, local leaf values
and FIT role positions; public evidence contains only counts/hashes/aggregate
diagnostics. No external data or weights. Dev folds reused; original689
sealed; official scores metadata only. Finite Bayesian ordering is bounded
feedback research, not complete Dream-RSI/RRSI or unrestricted source edits.

Initially protected strong actual T2/forest, same dictionary self/disjoint and raw22 independent dual. Three unseen local/path/interaction branches ordered only by their own actual inner feedback.
