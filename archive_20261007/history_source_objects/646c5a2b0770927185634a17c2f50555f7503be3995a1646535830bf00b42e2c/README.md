# Original PICNN mathematical engineering gate

Status: **15 PASS, 0 FAIL**, foreground CPU checks only. No officialFIT access,
research model training, real-fold evaluation, WMAPE calculation, submission,
background worker, external weights, or external datasets were used.

The checkpoint in `engineering_artifacts/` is a manually perturbed engineering
state. The one-sample, five-step supervised movement check is not saved as a
training prior. Its exact tensors and trajectory are recorded in JSON.

## Sources and interpretation

The primary sources actually read were:

- [Amos, Xu, Kolter, ICML 2017 paper](https://proceedings.mlr.press/v70/amos17b/amos17b.pdf),
  Sections 3.1, 3.2, and 5.1.
- [Author repository](https://github.com/locuslab/icnn).
- [Author PICNN source](https://raw.githubusercontent.com/locuslab/icnn/master/synthetic-cls/icnn.py),
  especially `f_picnn`, lines 219-254 of the version returned by the source reader.

Only algorithmic structure was used. This implementation is original PyTorch
code and is not a full reproduction of the author's TensorFlow implementation,
its experiments, bundle-entropy solver, pretrained parameters, or datasets.
Softplus smoothing, the fixed unit quadratic, FP64 Newton/Armijo, strict
stationarity gating, and the energy-gap primitive are this prototype's choices.

## Fixed architecture and proof

Inputs are 21 label-free feature values and a separate spout value, giving
`x:[N,22]`. The optimized variable is `z:[N,2]`, interpreted only as standardized
log targets in this version. The conditioning and convex hidden widths are 32;
there are exactly two convex hidden layers. There are 7,398 parameters.

Writing `sp(t)=log(1+exp(t))`, the computation is

```text
u1 = tanh(C1 x)
u2 = tanh(C2 u1)
h1 = sp(B1 (z * q1(u1)) + b1(u1))
h2 = sp(W+ (h1 * g1+(u1)) + B2 (z * q2(u2)) + b2(u2))
E(x,z) = ||z||²/2 + a(u2)·z + w+·(h2 * g2+(u2))
```

`B1`, `B2`, `q1`, `q2`, all conditional biases, and `a` are unrestricted.
`W+`, `w+`, `g1+`, and `g2+` use smooth Softplus plus a positive floor. The two
positive path weights are the hidden-to-hidden matrix and the hidden-to-scalar
output vector. The initial `B1`, `B2`, and all parameters of `a` are exactly zero.

For any fixed finite x, the first hidden layer is a convex function of z because
it applies a convex nondecreasing function to an affine function. Each element
of the next layer is a nonnegative sum of convex functions plus an affine
function, followed by a convex nondecreasing function. The scalar hidden output
is a nonnegative sum of convex functions. The linear head is affine in z and
the unit quadratic contributes Hessian I. Therefore the complete Hessian is
at least I wherever represented in real arithmetic. The positive hidden term
is nonnegative and the quadratic dominates the linear term at infinity, so a
minimum exists. Unit strong convexity makes it unique.

At initialization the hidden path is independent of z, and the linear head is
zero. Thus E is a function of x plus `||z||²/2`, giving the exact unique root
z=0 and Hessian I. This conclusion holds for any finite conditional encoder.

`smooth_softplus` uses a stable log-sum-exp without a finite-threshold linear
branch. Positive parameters remain positive after arbitrary finite updates;
they do not rely on a post-optimizer projection.

## Solver contract

`solve_argmin(model, x, initial_z=None, config=SolverConfig(), record_trace=False)`
returns detached per-row roots and diagnostics. All inputs and model operations
must be FP64. Each row independently stops at an absolute target-gradient
infinity norm of 1e-10. Default limits are 80 Newton updates and 40 Armijo
backtracks. The solver checks finite energy/gradient/Hessian, Hessian symmetry,
and the lower bound 1 before accepting a root. Any failed row rejects the whole
call through `StationarityError`, whose `result` is diagnostic evidence only.

The per-row Armijo condition has an explicitly saved eight-ulp energy rounding
allowance to tolerate cancellation near a stationary root. This does not relax
the final gradient threshold. The saved stress check actually triggers
backtracking on a stiff convex energy; its deliberately one-backtrack version
raises the expected failure and preserves its rejected state.

For a unit-strongly convex energy, a residual gradient also bounds distance to
the mathematical minimizer by its Euclidean norm. The infinity threshold is
a numerical acceptance condition, not symbolic exact optimization.

## Gradient primitives

`energy_gap(model, x, target_z)` returns `(gap, stationary_result)` with

```text
gap = E(x,target_z) - E(x,z_star.detach())
```

This is the Fenchel-Young gap of the convex energy at dual argument zero.
Danskin's theorem gives the parameter derivative of the stationary minimum,
so detaching z_star is appropriate at an accepted stationary root. The checks
compare this gradient to finite differences that solve new roots after both
parameter perturbations; they also verify target gradients. No objective
clamping is applied. Nonnegativity uses an explicit rounding/root tolerance.

The gap is not negative log likelihood and has no WMAPE improvement guarantee.
Convexity in z does not make fitting the network convex in its parameters.

`implicit_argmin_vjp(model, x, result, z_cotangent)` computes

```text
Hᵀ v = z_cotangent
VJP(t) = - derivative_t (E_z · v.detach())
```

This is the Hessian-solve implicit derivative of the smooth stationary argmin,
with respect to both x and every parameter. The current model's stationarity
is rechecked to reject stale roots. The primitive returns gradients explicitly;
it does not provide a custom-autograd training layer or a research fitting loop.
Checks compare it to solved-root finite differences for parameters, x, and
decoded positive targets.

## Public inference and saved state

```python
StrongPICNN(PICNNConfig())
SolverConfig()
FrozenTransforms(
    x_mean=..., x_scale=..., log_target_mean=..., log_target_scale=...,
    feature_names=..., target_names=..., scope=...,
)
LabelFreePredictor(model, transforms, solver_config).predict(features, spout)
```

The inference method accepts only `features:[N,21]` and `spout:[N,1]`. It has no
labels, query groups, reference rows, or cross-query aggregation. The prediction
contains standardized log targets, positive decoded targets, and solver status.
Malformed dimensions, FP32, nonfinite features, log of zero, and decode
overflow/underflow are rejected.

`FrozenTransforms` never estimates statistics itself. For future research, its
buffers must come solely from the permitted training partition. Concrete
feature names and target names are required before actual use. Placeholder
engineering names in this gate cannot establish semantic label-free provenance.
Residual targets are deliberately unimplemented until a residual definition and
frozen deployment parent are specified.

The inference checkpoint includes architecture parameters, all network tensors,
all normalization and log-target buffers, feature order, spout definition, target
names and mode, solver configuration, scope, source links, metadata, and torch
RNG provenance. It restores with a restricted `weights_only=True` load and
strict state matching. This is complete inference state, not a resumable
research optimizer/data/fold/training checkpoint.

## Optional future conditioning encoder

For fixed x, its encoder can be arbitrarily nonconvex, including a Transformer,
provided it never depends on z. Such an encoder may replace `condition1` or
`condition2` with outputs of the existing width 32; the enclosing tanh is still
applied. Biases and affine-z coefficients may depend arbitrarily on those
conditional representations. Multipliers of convex hidden activations must
remain nonnegative. Zero-initialized B1/B2/a continue to give argmin zero.

Attention among feature tokens belonging to one sample can preserve query
invariance. Attention across separate queries, batch normalization that uses
query batch statistics, or other cross-row operations destroys the checked
query-group invariance even if convexity in z remains intact. Dropout would
also require a separate deterministic inference contract.

The existing constructor and checkpoint format describe only the original
condition1/2 modules. A new Transformer phase needs its own explicit constructor
metadata and save/load protocol. This gate was not modified to include it.

## Reproduction and evidence

Run in the foreground:

```powershell
D:\python\python.exe -X utf8 -B 'D:\AI+钢铁\research\gpu_breakthrough_20261003\picnn_primitives\check_primitives.py'
```

The final run used Python 3.14.3, torch 2.11.0+cpu, one CPU thread, and seed
20261003. Final checks: **15 PASS / 0 FAIL**, 1.582 seconds excluding interpreter
startup. Source hashes and actual per-check measurements are in
`engineering_artifacts/checks.json`.

Selected measured results:

- 92 nonzero-parameter Hessian probes: minimum eigenvalue 1.0000259288120223.
- Four initializations across seven conditions: maximum root disagreement
  5.991651619297045e-12; maximum gradient infinity norm 6.062376295412619e-12.
- Target-gradient FD error 3.788858116138272e-12; Hessian FD error
  8.852696353756073e-12; torch autograd gradcheck passed.
- Danskin gap full-parameter directional FD error 1.4482061383436218e-12.
- Implicit prediction FD errors: parameters 5.765180000061321e-13,
  x 7.43030983962889e-12, decoded positive targets 3.8734428858822056e-11.
- Checkpoint state and restored predictions are bit-exact for the same runtime.
- Single declared engineering sample, five SGD steps: gap 0.0925 to
  0.046644148028214594; squared target distance 0.185 to 0.09328827537407623.

Preserved diagnostic files include multistart traces, deliberately rejected
stationarity, deliberately rejected Armijo search, complete checkpoint
constitution, and the supervised engineering movement trajectory. None is a
research score or official acceptance record. GPU throughput and real FIT
optimization have not been tested.

## Read-only review of the independent Transformer composition

At the parent's explicit request, `review_transformer_composition.py` read
`conditional_energy_v2/source/model.py`, its copied `primitive.py`, and the
parent's CPU model gate. It wrote only this directory's review artifacts and
did not alter those source files. Hashes before and after the review are equal.

Six additional composition checks passed with zero failures. Independent
full-parameter direction FD errors were 5.577037963389042e-12 for direct MAE,
1.5143233889070018e-12 for the energy gap, and 9.397430750235358e-15 for implicit
MAE. Every one of the 51 parameter tensors in the implicit arm matched the
explicit implicit VJP exactly. Fifteen representative entries covered feature
embeddings, attention projections, positions, CLS, readout, and convex heads;
their maximum FD error was 1.6022790871872417e-09. Query order, duplicate, and
chunk differences were at most 8.586881206085195e-17.

The separate Model constructor restored its same-arm state exactly. The generic
primitive checkpoint loader correctly rejected the Transformer state; that
intentional rejection is preserved. Important boundaries are the frozen-input
parameter-only linear surrogate, the raw binary spout last-column contract,
the absolute-loss nondifferentiability at exact target equality, and the need
for a complete custom constructor/arm/scaler/solver/training-provenance
constitution. GPU execution and real-data reliability remain unverified.

The review's source hashes and full results are in
`engineering_artifacts/transformer_composition_readonly_review.json`. It is
separate from the original 15-check mathematical prototype gate.
