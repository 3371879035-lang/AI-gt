# Paired supervision and finite-size error decomposition

Frozen verification v1 gave a +0.00232495 mean development score delta for the
inner-selected fold winners versus the actual earlier Product-PC control;
dev2 regressed. The coherent Attention branch averaged -0.00163937. Previous
control predictions reproduced bit-for-bit. These are reused local development
results, not platform predictions or untouched confirmation.

This version changes learning mechanisms, not seeds or optimizer parameters:

* Couple the three legal teacher views of each FIT row and penalize disagreement
  of their corrected absolute times. The three teachers independently exclude
  that row. A paired-mean branch controls the changed batch exposure.
* A worst-teacher-domain loss tests whether averaged supervision hides weak
  domains. It uses only FIT labels, with ordinary matched loss as its control.
* A two-coordinate target head models error as `intercept + slope*(N/n - 1)`.
  At full-FIT query size the second coordinate is zero. This is a testable
  finite-size hypothesis; no true asymptotic law is claimed.
* Teacher absolute level is a lawful optional feature. Feature Attention and
  target-conditioned predictive coding remain composable primitives.

Codex declares/tests these primitives. A fold-local learned surrogate chooses
unseen compositions, and the branching/batching/stopping DSL evolves by replay
of real history only. Eligible old independent recipes are imported only after
the new code exactly reproduces their actual saved prediction. Old ancestry
outside this new grammar is retained as source metadata, not invented edges.
All outer and original confirmation labels are physically absent here. Inner
query labels are selection-only and never inference inputs. No external data,
weights, API, RL, GPU or competition submission. Search and deadline bounds
follow the parent SETTINGS.json. No promotion follows from an inner maximum.
