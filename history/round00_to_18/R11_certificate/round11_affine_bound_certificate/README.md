# Fixed affine model family: exact rational score upper bounds

This is a search-space elimination result. It is not a new trained model,
new cross-validation achievement, or an upper bound on the competition itself.

## Tested family and relaxation

The included `results/oof_source.npz` is the saved round-ten OOF evidence.
For each target, predictions take the form

`baseline + w1*(oblique-baseline) + w2*(latent-baseline) + w3*(maxsat-baseline)`.

Weights may be any real numbers. Each of the six partitions and each target
may choose its own independent weights using all of its OOF labels. This is
more permissive than deploying one shared set of weights across partitions.
The three five-fold partition scores and three three-fold partition scores
are averaged separately, using the competition's sum-absolute-error score
within each complete OOF partition.

The verified upper bounds, rounded upward to six decimals, are:

| Mean score | Optimistic upper bound | Requested threshold |
| --- | ---: | ---: |
| Three five-fold partitions | 96.431663 | 96.500000 |
| Three three-fold partitions | 96.414373 | 96.500000 |

Consequently no shared unrestricted real-weight member of this fixed affine
family can reach both requested mean-score thresholds. Even the relaxed,
partition-specific family fails both thresholds.

## Why the certificate is an upper bound

For one target and partition, define `r = actual - baseline` and make each
column of `D` a fixed candidate prediction minus baseline. For any vector `s`
with `abs(s_i) <= 1` and `D.T @ s == 0`, every real weight vector `w` satisfies

`sum(abs(r - D @ w)) >= s.T @ (r - D @ w) == s.T @ r`.

Thus `s.T @ r` is a universal lower bound on absolute error for that case.
Divide by the exact positive label sum, combine the two target losses with
the competition coefficient 50, and subtract from 100 to obtain a score
upper bound. Averaging three such bounds preserves the upper-bound property.

## Exact arithmetic and verification

Each saved float64 number is interpreted as its exact dyadic rational value.
HiGHS proposes a numerical LAD solution and dual vector. A small rational
linear system repairs selected dual coordinates. Python `Fraction` then
checks every dual box constraint and every column equality exactly, and
calculates the bound and label sums exactly. Arbitrarily small numerical
equality residuals are not accepted as certificates for unbounded weights.

`results/certificates.json` contains 12 certificates: six partitions times two
targets. It also contains exact rational primal witnesses, so the numerical
optimizer's answer is bracketed by independently checked rational bounds.

Run the independent verifier without importing SciPy or any optimizer:

```bash
python verify_affine_bound.py
```

To regenerate the proposal and repaired certificates (requires SciPy):

```bash
python affine_bound.py --source results/oof_source.npz
python verify_affine_bound.py
```

Dependencies used: Python 3.12, NumPy 2.3.5, SciPy 1.17.0. The verifier uses
only NumPy and the standard library. `results/verification.json` records all
12 exact checks passing. SHA-256 in the certificates identifies the source.

## Scope

This excludes only the specified fixed raw-scale affine combinations. It does
not exclude new trained components, changed nonlinear steps, new features or
interactions, input-dependent weights, or additional intercepts. It says
nothing about an inherent noise ceiling or the official hidden-test score.
Using OOF labels to choose the optimistic weights is intentional for the
upper-bound relaxation; those optimized weights are not reported as an
independently validated model.
