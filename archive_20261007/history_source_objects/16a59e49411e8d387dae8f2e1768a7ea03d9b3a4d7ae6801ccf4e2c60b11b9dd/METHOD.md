# Functional tensor origins V7 — source preparation only

This is a new function class, not another Gaussian/IMQ/tangent bandwidth or seed
sweep. On 2026-10-02 a narrow search of `research` Python model sources and method
documents for functional tensor, TensorTrain, tensor-train and Tucker located no
actual prior implementation. That bounded search does not prove global novelty.

## What is implemented

`recommended_configs()` supplies five fixed structural starts in this order:

| ID | Inputs actually used | Learned function |
|---|---|---|
| `T_actual_T2` | Supplied final two columns | Exact canonical T2 control |
| `T_CP_direct` | Official raw first 22 only | CP sum of 22-factor separable products plus additive functions |
| `T_TT_direct` | Official raw first 22 only | Functional TT with 22 single-field matrix-valued cores plus additive functions |
| `T_CP_residual` | First 22 representation; final two only as output offset | Same CP topology with a lawful T2 mean offset |
| `T_TT_residual` | First 22 representation; final two only as output offset | Functional TT log correction to lawful T2 means |

Every scalar field has bounded constant/tanh/squared-tanh/RBF basis functions.
RBF centers and widths are trained from FIT initialization; all FIT mean/scale
and initial quantiles are frozen before query evaluation. TT contracts a first
1-by-rank core and subsequent rank-by-rank cores, followed by two linear heads.
CP uses positive bounded field factors and sums their log-products to avoid
overflow. Neither expands a 6-to-the-22 coefficient tensor. Rank is fixed at 3
in the supplied starts and limited to 4 by the API. A fixed small L2 and head
group penalty discourages excessive capacity; it is not rank adaptation.

Direct functions predict `FIT_mean_y * exp(bounded_output)` and do not read T2
slots, even for preprocessing. Each residual function predicts supplied T2 times
`exp(bounded_output)`; its zero checkpoint is byte-exact T2, including dtype.
Both positive outputs share tensor channels but have distinct learned heads.
The objective is smoothed absolute error in original units divided by FIT-only
target means, averaging the two targets, plus the fixed regularizer. This
approximates the two-target WMAPE objective; it is not Gaussian evidence or
log-MSE, and it does not incorporate an official score.

All sources are initialized and trained locally from scratch in CPU float64,
one Torch thread. Budget is 180 updates, hard-capped at 200, checkpointed every
10 updates plus the last. No layers/rank/seed grid is supplied. All checkpoints
follow the same complete FIT trajectory. Selection labels select a checkpoint
only; they do not alter the objective, optimizer, preprocessing or stopping.
`fixed=steps` physically discards selection before even unpacking it, then trains
exactly those updates. This supports frozen label-blind refits. `fit()` returns
steps/curves/parameters and `predict()` returns positive NumPy n-by-2 output;
the caller owns serialization and dataset provenance.

## Why this differs from historical paths

Old Product interactions, sparse selected field pairs, ANOVA covariance and
input/parameter Jacobian priors have a different contraction/function class.
TT matrix products retain interactions of three and more fields while passing
small learned intermediate ranks; CP instead constrains them to a sum of
separable products. This is not GrowNet's successive weak learners or the old
GP's fixed function posterior. The residual origin changes the function class
while preserving an audited mean; the two direct origins are independent of
that mean and can reveal whether its residual framing is limiting. These are
testable hypotheses, not evidence of score improvement.

## Primary method basis and limits

Gorodetsky and Jakeman describe functional TT as learned univariate functions
arranged in matrix-valued cores, including nonlinear kernel parameterizations:
[Gradient-based Optimization for Regression in the Functional Tensor-Train
Format](https://arxiv.org/abs/1801.00885).
The implementation here is a bounded small adaptation, not their full optimizer,
rank adaptation or benchmark reproduction.

Gorodetsky, Safta and Jakeman study gradient learning of tensor-network function
models and compare network topologies:
[Reverse-mode differentiation in arbitrary tensor network format: with
application to supervised learning](https://www.jmlr.org/papers/v23/21-0225.html).
This module relies on Torch differentiation of its own small contractions; it
does not implement hierarchical Tucker or claim their benchmark advantage.
Both primary pages were read during source preparation. No paper weights, code,
external datasets or service were loaded.

## Data boundaries and overfitting diagnostics

Input shape is 24: official fields followed by caller-supplied canonical T2
predictions. Direct models mathematically ignore the final two slots. Residual
and control models cannot prove those predictions' provenance: the caller must
establish strict row-excluded FIT predictions and FIT-only query predictions
under the same IDs, folds and recipe. The explicit return flag reports this
unverified requirement, rather than asserting that synthetic test arrays are
legal real OOF data. There is no file, row-ID, teacher or network lookup.

Curves record FIT and selection WMAPE, their gap, FIT log-error means, additive
and tensor RMS, contracted-state RMS and head-channel norms. High train scores
are not validation evidence; stable contractions are not generalization
evidence. Inspect these alongside actual matched local T2 and stronger frozen
local controls. Historical development folds have been reused; a positive
inner result still needs independently frozen label-blind matched refit and
honest confirmation. Nothing here warrants a submission or C063 comparison.

`test_model.py` checks synthetic engineering properties only: exact T2 fallback,
direct independence, fixed/selection isolation, positive stable decode,
serialization, nonzero three-field interactions and core gradients, bounded
rank/budget and FIT-only preprocessing. `READY.json` will record actual tiny
test status and hashes; no full training or measured contest claim is made.
