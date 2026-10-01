# Finite parameter-tangent function covariance, V3

This changes the function covariance and solve, rather than extending failed
GrowNet/RFM budgets or scanning their seeds. It uses only current official FIT
rows and targets. It is not TabPFN or an externally pretrained neural kernel.

## Actual feedback motivating the new mechanism

The prior v2 dev0 GrowNet WMAPE-corrective curve increased training score from
96.462111 to 97.237226 while selection fell from 95.974187 to 95.271949. Its
best checkpoint was actual GP stage zero. Crossfit RFM taskwise dev0 began at
train 99.843713 versus selection 94.305346. All v2 line winners returned to
their old actual controls; no new algorithm improvement is inferred from that
fallback. These are reused local developer-fold diagnostics, not official
scores or new independent holdouts.

Earlier evening v14 derivatives were derivatives of six FIT product-expert
outputs **with respect to input fields**. They changed contextual retrieval
distance. This mechanism differentiates two network latent outputs **with
respect to network parameters**, then uses their Gram matrix directly as a
two-output function covariance. The distinction was checked in actual v14
`gradient_worker.py`: `autograd.grad(yy.sum(), xx)` differentiated input `xx`.

## New function prior and controls

Every recipe first independently trains the actual `JointKernel` GP for 100
fixed FIT updates, with no selection. This is the same starting procedure as
v2 `G_gp_base`, **not necessarily the old selection-chosen J_learned epoch**.
It remains frozen thereafter. Its scalar Iron/Time coupling defines the latent
coordinate; query inference always decodes predicted Time.

A width-12 two-hidden-layer teacher defines two latent residual functions.
Four recipes are returned by `recommended_configs()`:

- `TF_actual_GP`: exact fixed-100 GP, no teacher or new solve.
- `TF_random_head`: random teacher; only head-parameter Jacobians form the prior.
- `TF_random_parameter`: same random teacher; all parameter Jacobians form it.
- `TF_fit_parameter`: independently FIT-trained teacher, all parameter Jacobians.

The random head-only prior has zero cross-output blocks because the two heads
own disjoint parameters. All-parameter derivatives include shared hidden
parameters, producing actual cross-output covariance. This is not a new neural
network ensemble or merely two independent output heads.

Let `J_i` be the `(2,p)` parameter Jacobian at FIT/query row i, normalized by a
single FIT-only mean Jacobian norm. The declared function prior is
`Cov(delta_f_i, delta_f_j) = a^2 J_i J_j^T`, with unit-normal parameter-change
coefficients and two observation-noise scales. The Gaussian posterior mean and
matrix-determinant marginal objective are solved analytically in p-dimensional
weight space. FIT Adam updates only amplitude and two noise scales; teacher and
GP remain frozen. This is an exact conditional linear-model solve **given the
empirical features**, not exact Bayesian marginalization over the teacher or
an infinite-width NTK theorem.

The FIT-trained teacher uses 40 fixed full-batch residual-MSE updates plus a
fixed parameter penalty; its training period is never selected on query labels.
Its FIT-trained Jacobians can reflect FIT noise. The tangent ridge/prior and
estimated FIT noise constrain that additional function space, but they do not
guarantee generalization or eliminate training-noise memory. The random/head
controls specifically test whether learned teacher geometry adds value. No
cross-fitting is claimed for this teacher: it is trained on its own FIT rows,
not an imported model trained on the complete competition dataset.

## Source basis and limits

[Jacot, Gabriel and Hongler (2018)](https://arxiv.org/abs/1806.07572) define the
parameter-gradient NTK and analyze the infinite-width limit. [Lee et al.
(2019)](https://arxiv.org/abs/1902.06720) analyze parameter Taylor linearization
around initialization. Our finite-width, optionally FIT-trained derivative
model is a local borrowing of function-space linearization; it is not their
limit theorem, not an exact reproduction of their experiments, and no paper
supports a guaranteed competition improvement.

## Protocol and budget

API: `create(cfg).fit(x,y,selection=(sx,sy),fixed=None,seed=0)` and
`predict(x) -> positive (n,2)` arrays. Recommended width=12, base_steps=100,
teacher_steps=40 only for FIT teacher, max_steps=60 posterior hyperparameter
updates. No depth or seed sweep is proposed. Every worker uses one BLAS/Torch
thread. Feature derivatives use row chunks of 64; posterior algebra is in
parameter dimension rather than a dense `2n` by `2n` covariance.

`fixed` is the frozen number of posterior hyperparameter updates. The GP and
teacher periods remain recipe constants. `fixed=0` is byte-exact fixed GP
control, and selected step zero is explicitly reported as fallback, not new
progress. At nonzero checkpoints selection only chooses the completed posterior
epoch. With fixed provided, selection arrays are not read. No query label enters
preprocessing, a teacher, derivative features, posterior coefficient solve,
noise fitting or graph policy reward. Base/teacher/FIT trace and selected epoch
must be archived before blind outer refit.

Curves retain actual training/selection WMAPE, gap, covariance scope, prior
amplitude, noise, coefficient norm and whether tangent correction is active.
Parameter norms or evidence improvement are not official scores. Engineering
checks cover exact same-GP control, derivative finite differences, Gram PSD and
real cross-output blocks, fixed perturbation isolation, selection-trajectory
invariance, finite positive prediction and pickle equality. No big training was
performed by the implementation agent.
