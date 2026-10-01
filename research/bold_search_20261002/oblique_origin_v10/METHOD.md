# Oblique ridge pursuit V10 — source ready, no official training

This bounded module changes where nonlinear interactions are learned. A small
number of FIT-trained linear combinations of the 22 fields feed one-dimensional
natural cubic spline functions. Projection directions and spline coefficients
are genuinely modified, with all coefficients re-solved after every trial.
It is independent of external data, weights, online inference, R and Julia.

## Actual historical evidence and homology

The accessible B013 implementation (`research/overnight_20260930/projection.py`
and `structural_alternatives.py`) computes four PCA or residual-sliced moment
eigenvectors once. It then freezes those directions and fits additive splines or
neural heads on the projected view. All nine recorded aggregate configurations
failed to improve the matching historical parent. Re-running those coordinates
with additional slices, knots or head depth is not this proposal.

The 2026-09-24 mechanism report records 51 learned-projection configurations but
their complete source is absent from that directory. We therefore cannot claim
this is the first PPR-like implementation anywhere in the project history. The
new mechanism differs from the actually readable one-shot B013 source; missing
archive source remains an explicit homology limitation.

V8 MARS actually grew axis-aligned order-three terms, but its independent direct
models remained below matching T2. Its selected dev2 residual had zero active
hinges: an initial linear correction gained inside the reused inner split and
lost -0.0431593 points in frozen local outer evaluation. Increasing that model's
knot count or seed would not address the failed mechanism.

Root's latest V9 actual feedback reports orthogonal tensor direct gains over the
older weak tensor control of +0.9080/+0.0400/+1.06977 across the three outer folds,
but deficits of about -0.734/-0.771/-0.841 versus stronger local ancestors. Its
residual inner path falls back to zero. This paragraph records a parent handoff;
this subtask has not independently audited V9 representative curves. It does
not establish that oblique coordinates explain V9's remaining deficit.

## Primary method background

PPR represents a response by a sum of flexible functions of unit projection
directions. The original algorithm jointly optimizes each function and its
direction, and can revisit older terms. These structural facts are supported by
[Friedman and Stuetzle's author-hosted paper](https://sites.stat.washington.edu/wxs/Learning-papers/projection-pursuit-regression.pdf),
the primary full-text [Bayesian PPR paper, section 2.1](https://arxiv.org/html/2210.09181v1),
and the [official R `ppr` optimization descriptions](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/ppr.html).
Natural spline functions extend linearly beyond their boundary knots.

For fixed directions, spline coefficient fitting is a small linear-system
problem. The [Hokanson–Constantine variable-projection paper](https://arxiv.org/abs/1702.05859)
motivates eliminating coefficients during direction search. Our finite IRLS and
sphere-tangent trial procedure is neither that paper's Grassmann Gauss–Newton
optimizer nor BPPR/SMART, and inherits none of their theoretical guarantees.

## Implemented fitting procedure

1. FIT-only feature mean/scale and target mean scaling. The direct model reads
   only the first 22 columns, even if T2 slots are present or NaN. The optional
   residual model requires positive lawful T2 Iron/Time predictions in columns
   22/23; the caller must establish their row-excluded provenance.
2. Independent direct prediction begins with a jointly fitted affine raw-field
   function. Residual prediction begins with exact T2, with no activated affine
   residual function. Each accepted residual ridge adds an intercept and a
   learned one-dimensional function; possible bias gains must be separated from
   oblique-shape gains by the fixed-direction controls.
3. A complete step proposes a small FIT-derived unit direction, adds its four
   natural spline coordinates, and globally refits all coefficients. Direct
   branches include affine terms; the residual branch has no raw-field affine
   retrofit. Directions use FIT residual correlation / PCA / axes only.
4. Learned modes propose tangent updates to direction vectors using FIT error
   and spline derivatives. During proposal generation, knots and normalizers
   are held fixed. Every actual trial recomputes FIT-only knots/normalizers and
   all coefficients, and is accepted only if its actual new penalized FIT
   objective is lower. This is a safeguarded approximate search, not an exact
   derivative of the coefficient-eliminated objective.
5. `stagewise` updates only the newly born direction. `corrective` revisits all
   existing directions. Both globally re-solve coefficients. Backward deletion
   also performs a real full coefficient refit and requires a lower FIT
   objective. The zero-term residual state always returns exact T2.

The targets are normalized original-unit Iron and Time. Four finite IRLS passes
approximate a smooth absolute loss with normalized smoothing width 0.02, plus
coefficient regularization, sampled spline-curvature penalty and a term penalty.
For Q=2 outputs the coefficient penalty is `sum(C * (R @ C)) / (2*Q)`;
its stationarity equation is `(A.T @ W @ A / n + R) @ c = A.T @ W @ t / n`,
matching the actual IRLS normal matrix. A separate converged synthetic check
verifies this factor and a finite-difference gradient; it does not assert the
four-pass research budget reaches exact stationarity.
This is not an exact optimizer for the official dual WMAPE. Physical WMAPE and
score are recorded separately at each completed step. Positivity uses a fixed
guard after prediction; this also makes physical scoring differ from the
unclipped optimization objective.

Four full steps, four bases per direction, two corrective sweeps, four bounded
direction trials per visited term and four IRLS passes limit computation. These
are a finite fixed recipe, not an epoch/seed/step-size sweep. The implementation
accepts a hard cap of eight complete steps for integration safeguards, but the
recommended recipes all use four. Its actual compute time on official FIT rows
has not been measured here. Small synthetic module checks took under one second.

## Five fixed structural recipes

`recommended_configs()` returns:

- `P_axis_direct`: FIT-selected field axes with the same four-basis function and
  coefficient solver. Directions are never updated.
- `P_fixed_pca_direct`: FIT-only PCA axes, frozen, with the same function solver.
- `P_learned_stagewise`: optimize each newly born oblique direction; keep older
  directions fixed. Coefficients remain globally corrective.
- `P_learned_corrective`: revisit old and new directions and globally refit.
- `P_T2_residual`: genuine learned oblique original-unit offsets to lawful T2.

The fixed controls share per-term function capacity and checkpoint budgets;
they need not accept the same number of terms. Actual term counts and refits must
be reported. PCA versus learned also changes initialization, so that comparison
tests the full mechanism, not a perfectly isolated update-only causal effect.
Stagewise versus corrective is the closer shared-initialization comparison.

Root must add the existing actual T2 and actual stronger forest controls.
Beating affine/PCA/axis alone is not a research improvement. No C063 source or
score has been synthesized, and local scores must never be subtracted from the
official receipt.

## API and protocol

`create(cfg).fit(x, y, selection=None, fixed=None, seed=0)` returns
`steps`, `curves`, `parameters`. `predict(x)` returns positive finite `(n,2)`
NumPy outputs. `steps` means complete pursuit checkpoints. The seed argument is
accepted for caller compatibility; this recipe is deterministic and repeated
seeds are not independent model variants.

The model, fit result and parameter metadata all expose
`direct_origin_reads_baseline_slots` (false for direct, true for residual),
`fixed_ignores_selection=true` and `selection_labels_in_optimizer=false` for
full-export gating. Directions, knots and coefficients in `parameters` are
private fitted artifacts: public aggregate reviews must not copy trained weights.

Selection rows/labels score completed checkpoints only. They never participate
in direction proposal, coefficient solve, knot fitting, pruning or optimizer.
The entire FIT trajectory remains identical under selection feature/label
perturbation. Without selection, the fixed complete path's last checkpoint is
returned. With selection, the best completed own-inner checkpoint is restored.
`fixed` physically discards the selection object before parsing it and repeats
the exact same FIT procedure through the frozen integer checkpoint. Selected
versus fixed checkpoint predictions are byte-identical in the module check.

The saved model removes its FIT design rows and targets. It retains fitted
normalizers, knot summaries, coefficients, direction trajectories and aggregate
curves. Source/config/checkpoint must be independently frozen before blind outer
refit. A separate evaluator may read outer targets after all prediction hashes
are complete; query labels must remain physically absent from teachers/workers.

The repeated development splits remain adaptive local evidence. Small parameter
counts, natural boundary behavior and positive outputs do not prove absence of
overfitting. Repeated negative results must change the mechanism, not merely add
terms or epochs. Residual teachers can still induce FIT-OOF versus query-teacher
distribution drift even when each teacher lawfully excludes its own query.

## Verification actually completed

Thirteen synthetic engineering checks passed: actual supervised direction changes,
lower FIT objective after accepted updates, fixed-axis/PCA direction immutability,
stagewise versus corrective visits, complete FIT trajectory isolation, frozen
replay including hostile selection discard, direct T2-slot independence, exact
zero residual/step-zero T2, finite positive extreme inputs, pickle reproduction,
natural boundary linearity, FIT-only preprocessing, in-fit one-thread enforcement
structural config / integer-checkpoint guards, and objective/IRLS stationarity
with a hand-formula and finite-difference check.

These checks use generated tiny arrays only. No official training, independent
outer confirmation, full export, official submission, or performance claim has
been completed in this source-preparation subtask.
