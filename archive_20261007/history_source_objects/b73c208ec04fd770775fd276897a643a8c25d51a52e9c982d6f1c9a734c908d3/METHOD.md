# Two-target OOF-T2 residual function prior, V4 source preparation

This is source preparation only. Actual T2 cache provenance is not certified by
this model; the separate caller audit must pass before real experiments run.
The model opens no dataset, teacher, model bank or network connection.

## Changed starting point and history comparison

V3 tangent winners remained negative against their matched frozen GP on mean
outer (+0.002498, -0.003783, -0.023692). FIT-trained teacher geometry was most
negative in dev2. This version does not deepen that teacher or change its seeds.
It removes own-FIT GP supervision entirely. Instead FIT training error targets
are `log(actual_y) - log(row-excluded_T2_prediction)` for **both** Iron and Time.
At query, base predictions must be from a teacher trained only on the current
FIT partition, whose labels exclude all query rows.

Earlier `self_dream_t2_20261001/residual.py` already learned lawful OOF T2 errors.
That history is acknowledged: this is **not** the first use of T2 or OOF. The
earlier model chiefly corrected Time using raw/expert contrasts, nonlinear
Product/Attention-PC, sign-magnitude decomposition, linear ridge or a local
weighted median. Here two-target log residuals use an analytic vector-valued
function posterior with random parameter-Jacobian covariance or explicit IMQ
function features. It has no expert measurement-noise decoder, PC energy step,
test-fitted teacher or sample-level routing gate. The structural prior and the
supervision starting point are distinct from the prior failed GP residual fit.

## Input and responsibility boundary

`x` has exactly 24 columns: 22 official numeric fields then two lawful T2
predictions in Iron/Time order. These are **predictions**, never appended true
query outcomes. The model does not use anonymous IDs or infer chronology.
The caller must prove every FIT prediction is row-excluded and query predictions
come only from FIT teachers, using real identities, hashes and disjoint support.
The model cannot derive that evidence from two numeric columns. Its metadata
explicitly says `baseline_provenance_checked_by_model:false`.

Fitting a whole-data T2 and passing its in-sample FIT predictions would violate
the proposed experiment contract even if query labels were otherwise absent.
Deployment must similarly use the verified full-training mean model recipe,
not an unexplained cached test table or arbitrary old submitted CSV.

FIT units are target means. Conditional features are raw official fields plus
log baseline predictions in those FIT units; means/scales and IMQ knots use FIT
only. Residual targets are two normalized log ratios, with the units cancelling
algebraically. Query labels never enter any prior, normalization or optimizer.

## Four recipes

- `TR_actual_T2`: returns the final two columns directly, preserving values and
  dtype. No posterior parameters, fit, row lookup or rounding correction.
- `TR_random_head`: fixed random width-12 teacher; head-only parameter Jacobians,
  hence independent latent output covariance blocks.
- `TR_random_full`: same random teacher with all parameter Jacobians, introducing
  real cross-target covariance through shared hidden parameters.
- `TR_imq_function`: six FIT quantile centers per conditioning field, IMQ main
  functions and seven declared low-rank pair-function channels; separate output
  coefficient blocks. Named pairs are historical input priors, not new findings
  selected with query labels. Includes the two legitimate T2 baseline features.

Random teachers are never trained on residuals. This explicitly removes the
negative v3 FIT-trained teacher branch. For each fixed function matrix Phi,
coefficients have a unit Gaussian prior, predictions use its exact Gaussian
posterior mean, and FIT marginal evidence trains one amplitude and two residual
noise scales. The conditioning features may depend on lawful OOF predictions;
the conditional evidence does not integrate over uncertainty in those T2
teachers. Interpreting its noise as an irreducible floor or calibrated search
significance would be incorrect.

The parameter-tangent foundation remains [Jacot et al.](https://arxiv.org/abs/1806.07572)
and [Lee et al.](https://arxiv.org/abs/1902.06720). This is a finite local
implementation, not an infinite-width theorem or original-author experiment
reproduction. Historical controls must be measured on matching local splits;
no official score is a fitting input or difference baseline.

## Training and refit contract

API is `create(cfg).fit(x,y,selection=(sx,sy),fixed=None,seed=0)` returning
steps/curves/parameter count and `predict(x)` returning positive `(n,2)`.
`recommended_configs()` gives four pure dict configurations. Width=12 and
max_steps=60 are fixed default budgets; maximum posterior updates is 100.
Single-thread Torch/BLAS, Jacobian chunks of 64, weight-space covariance algebra.

Only completed internal selection checkpoint metrics choose an epoch. With
`fixed` supplied, selection is physically ignored, including malformed objects.
Stage zero returns actual supplied T2 verbatim. If selected, it is reported as
fallback, never a new method gain. There is no post-hoc outer-selected mixing
factor or altered row prediction. The Bayesian posterior itself determines
correction shrinkage; decoded residuals have a declared log bound [-1,1].

Residual labels from OOF teachers may have different variance or mean than
query residuals from a larger FIT teacher. This teacher-size shift remains a
real limitation: OOF removes self-label fitting, not all training/deployment
distribution differences. Reused developer folds are not untouched holdouts.

Tiny tests cover exact actual baseline including dtype, malformed selection
ignored in fixed mode, selection-independent parameter trajectory, positive
prediction/pickle equality, honest baseline provenance flags and strict input
shape. They cannot establish actual OOF teacher provenance or contest gains.
No official-data training is run by this implementation agent.
