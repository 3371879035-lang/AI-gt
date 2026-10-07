# Frozen check of paired teacher supervision

This is an isolated new source version. The completed paired search is not restarted.
Freeze each graph, step count, mix and seed using its actual inner result, including
the fold winner, matched multi-fit control, coherent Product consistency, paired-mean
sampling control, teacher-level independent supervision control, and finite-size
Attention consistency. These are 18 refit jobs, with duplicate recipes where a winner
is also a coherent family; they are not 18 independent architectures.

Reuse only the audited, row-excluding outer multi-size teacher views already created
by verification_v1. Workers accept a strict allowlist with no query targets and do
not run selection callbacks. Validate deterministic model save/load and the actual
historical multi-fit control prediction exactly. Only after all frozen workers finish
does a separate metrics process read the matching historical outer targets.

Compare against the same-fold local T2, previous Product-PC, previous multi-fit
Product-PC and previous inner-selected fold winner. Iron is unchanged: total-score
deltas are 50 times the reduction in Time WMAPE. Official scores are never reward,
calibration, early stopping or a local comparison denominator.

These outer development folds have been reused. The original 689 confirmation
set stays outside search and this check. Small positive values do not establish a
submission improvement; the noise floor has not been calibrated. Pairing exposure
and teacher-level controls separate new supervision from a bigger batch and an
extra legal input. No new external weights, data or paid calls are used.
