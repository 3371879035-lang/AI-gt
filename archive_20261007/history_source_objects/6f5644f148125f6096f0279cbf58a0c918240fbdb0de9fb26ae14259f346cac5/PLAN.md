# CJ-OM v1 implementation plan

## Why this line is different

The failed E235 probes fit residuals or scalar blends on predictions made by
experts that had already seen those rows. Their FIT gains therefore did not
test a row-excluding map. CJ-OM changes the supervised equation: it learns a
counterfactual mixture with each expert removed, then adds a residual whose
columns are projected away from the parent and the mixture. The map is fitted
only on rows excluded from the checkpoints that produce its predictions.

## Inputs and frozen boundary

Use only the three existing `dev0/dev1/dev2` manifests under the E235 warm
expert capsule. Each manifest has 13 exact expert entries, a `selection` stage
with 1100/1101 fit rows and 276 query rows, and a `refit` stage with
1376/1377 fit rows and 688/689 outer query rows. The selection query rows are
inside the refit fit set and disjoint from the outer query. The original
`distribution.py`, `warm_sharpness.py`, checkpoints, and parent source stay
read-only. No test files, official scores, or outer labels are read.

The read-only preparation audit is [prepare_cj_om.py](D:/AI+钢铁3/research/cross_project_diagnosis_20261004/cj_om_v1/prepare_cj_om.py).
It checks the source, checkpoint, metadata, and row identity hashes without
training. It writes `PREPARED.json` only in this new output directory.

## Exact computation after admission

1. Load the 13 selection checkpoints and evaluate their Time predictions on
   the 276 selection-query rows. This matrix is the only map-fitting matrix.
2. For each expert `q`, solve a fixed nonnegative simplex ridge problem with
   `w_q=0`, `sum(w)=1`, and `lambda=0.01`. Do not tune the regularizer or
   choose an expert subset.
3. Load the 13 refit checkpoints, evaluate the outer query, apply every frozen
   leave-one-expert-out weight vector, and average the 13 counterfactual
   predictions.
4. On the selection-query rows, form expert deviations from the fixed parent.
   Project them against an intercept, parent Time, and the CJ mixture using the
   fixed projection. Fit one fixed-ridge closed-form residual to the Time
   target, then apply that projection and coefficient to the outer query.
5. Report all three folds and controls: parent, equal mixture, CJ, and CJ plus
   the orthogonal residual. Do not inspect outer labels until every artifact,
   source hash, and control gate is frozen.

## Admission and stop rule

The line is admissible only if all three folds pass the exact source/row/hash
gates. A deployment candidate requires nonnegative paired fold deltas and a
mean Time WMAPE improvement greater than `0.000128`, the arithmetic needed to
move the known E235 receipt from 96.5136 to 96.5200 with Iron unchanged. Any
mixed or smaller result is a completed diagnostic, not a ZIP. No parameter,
seed, expert-count, or epoch sweep is allowed after seeing fold results.

## Cost and deadline

The existing-manifest implementation requires no training: 78 checkpoint
loads/inferences and 39 small convex solves. A truly fresh row-excluding bank
for every outer-training row would need about 195 expert trainings (3 outer
folds × 5 inner blocks × 13 experts), so it is a separate, high-cost phase and
is not silently substituted for this proposal.

## Current status

`PROPOSAL_ONLY_NO_TRAINING`. No candidate ZIP has been created and no official
submission has been made. The explicit limitation is that 276 rows per fold
are row-excluding map-fit rows; this is strict for those rows but not a fresh
leave-one-row-out reconstruction of all 1376/1377 outer-training rows.
