# Orthogonal functional tensor V8 — prepared source, not an efficacy result

The previous V7 independently audited 21 inner and 17 blind outer jobs. Direct
CP/TT did not beat actual stronger V5 controls. Most middle checkpoints were
dominated by additive RMS around .20 while tensor RMS was around .001; some
folds activated the tensor late, others had increasing training/selection gaps.
The only new inner winner, dev2 CP residual, gained .01044 locally and lost
.15269 in blind outer. Those observations motivate this hypothesis; they do
not prove an additive shortcut is the complete cause or that V8 will improve.

## Fixed structural recipes and genuine control

| ID | Method | Function origin |
|---|---|---|
| `O_TT_original_direct` | `tt_direct_control` | Exact old V7 TT direct numerical code |
| `O_TT_orthogonal_direct` | `orth_tt_direct` | Raw official 22-field TT with FIT-additive-span projection and profiled original-unit head |
| `O_TT_orthogonal_residual` | `orth_tt_residual` | Same representation; lawful T2 means only as output offsets |
| `O_Additive_profile_direct` | `orth_additive_direct` | Same frozen FIT additive basis and original-unit head, no TT |
| `O_Additive_profile_residual` | `orth_additive_residual` | Same additive-only head with a lawful T2 output offset |

The complete old definitions were copied from the actual immutable V7 snapshot
whose SHA-256 is `d8f9c2f9762dcb35295cecae8cb8f86b13c3f2fdabd9e737688805ec91315a9a`.
Control routing changes only its method string back to `tt_direct` before
calling that class. A tiny numerical check compares it with the original frozen
source, at rank3, max180 and seed20261002; root still owns the real-fold control
comparison. Model source never imports a mutable historical stage.

The three existing TT recipes use rank3 and at most180 updates; rank<=4 and
updates<=200 are hard limits. No rank/seed/step sweep is proposed. CPU float64
and one Torch thread are used. Query labels do not fit coefficients or select
statistics. `fixed=steps` physically discards even malformed selection objects
before unpacking them; normal selection only chooses a checkpoint from the
same full FIT trajectory. Zero residual checkpoint returns exact T2 with its
input dtype. API and pickle behavior match the existing worker.

The two additive-only controls use no TensorFunction object, TT states or core
parameters. They use the exact same frozen FIT scalar basis, original-unit
target coordinates, head ridge, IRLS iterations and positive floor. Their one
atomic profile is checkpoint1; checkpoint0 is the unchanged mean baseline or
exact T2 residual baseline. Fixed steps must therefore be0 or1 for these two
methods; this is a control solve, not a shortened TT training budget. The
controls are deterministic and seed-independent. Comparing them with the
corresponding orthogonal-TT graph separates the output-head change from tensor
interaction benefit. TT recipe trajectories remain numerically unchanged.

## FIT-only projection and representation

The TT still uses learned, single-scalar univariate core functions contracted
across all22 official fields. A separate additive basis uses initial FIT
univariate RBF/tanh functions and is frozen. FIT statistics standardize its110
nonconstant columns; a constant yields matrix A with111 columns. Its FIT-only
SVD pseudoinverse uses declared relative cutoff1e-10.

For contracted TT state T, P=A^+T and U=T-AP. U is orthogonal to the retained
FIT column span of A, up to finite precision. Per-channel normalization uses
FIT U standard deviations with floor max(1e-6, .01*FIT raw-T standard deviation).
This removes overlap with this particular frozen additive span, not with every
possible univariate function: trainable TT basis shifts can express other
univariate functions. It would be inaccurate to call U guaranteed pure
high-order interactions.

New query state is Uq=Tq-AqP using cached FIT P, normalizers, basis and head.
It never recomputes projection, pseudoinverse, statistics or head on a query
batch. FIT-only SVD is outside the optimizer; gradients flow through T, AP and
FIT state normalization. The source retains no query labels or row lookup and
does not open model/data files or make network calls.

## Approximate variable projection in original units

Features F concatenate A and normalized U. Let u be FIT mean targets. Direct
baseline is u; residual baseline is the lawful T2 mean supplied by the caller.
Both fit normalized residual target t=(y-baseline)/u and predict
baseline+u*(F theta). Thus weights correspond to FIT WMAPE denominators rather
than log-squared error or official feedback.

Each target head profiles the declared smooth absolute objective using initial
unit weights plus three deterministic IRLS reweightings. At each solve:

`(F.T W F / n + .001 I) theta = F.T W t / n`

`W_ii = 1 / sqrt(residual_i^2 + .001^2)`.

Torch differentiates through the linear solves and reweightings. A small fixed
core penalty regularizes the outer core update. This is finite-iteration
approximate profiling, not an exact L1 optimum, Gaussian evidence, or a claim
that head convergence was reached. Curves record both the last solved normal
equation residual and final Charbonnier stationarity; the latter can remain
nonzero. Additive head coefficients are solved with the profile, rather than
escaping via a separately Adam-trained additive skip.

The output has a fixed positive floor1e-5*u. The IRLS objective is for the
unclipped linear response; training and prediction apply that floor. If it is
active, clipping changes the objective relative to the profiled linear head.
FIT/query clipping fractions must therefore be inspected and no exact-profile
claim is justified. The floor has no learned query calibration.

## Provenance, evaluation and limits

Input has24 columns. Direct recipes mathematically ignore the final two slots,
including their values during preprocessing. Residual uses them only as output
offsets; caller must prove row-excluded FIT T2 predictions and FIT-only query
predictions with actual IDs/folds/recipe. The explicit audit flag reports that
the model cannot establish this itself. Query/outer labels, official scores,
pretrained weights, external data and services have no fitting role.

Record projection leakage, normalized interaction variance, additive/tensor
head RMS, profile stationarity, positivity clipping, FIT/selection gaps and
matched local stronger controls. Development folds are reused; positive inner
feedback still needs graph/epoch freeze and label-blind outer refit. C063 and
official96.5134 are not local controls for this source.

Narrow historical search of research model/METHOD sources found no existing
FIT-additive-span orthogonal TT with a profiled original-unit head. Old ANOVA,
factor-state whitening, GrowNet and RFM have different representation/update
mechanisms. This bounded check does not establish global novelty.

The underlying functional tensor family is related to primary papers already
read during V7 preparation:
[Gradient-based Optimization for Regression in the Functional Tensor-Train
Format](https://arxiv.org/abs/1801.00885) and
[Reverse-mode differentiation in arbitrary tensor network format](https://www.jmlr.org/papers/v23/21-0225.html).
This is our own bounded projection/IRLS adaptation, not their full algorithms,
an exact paper reproduction or unrestricted model-driven code research.

`READY.json` records actual synthetic tests and source hashes only. No real-data
training, local effectiveness score or submission has been produced here.
