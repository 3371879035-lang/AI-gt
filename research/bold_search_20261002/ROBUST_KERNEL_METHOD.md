# FIT-only robust joint functional kernels

This version changes the loss and coefficient estimator of the actual local
`joint_kernel_v5/J_learned` ancestor. It is not TabPFN, an exact Student-t GP,
or a source of official test-score estimates. The old learned joint Gaussian
functional kernel is an unchanged numerical control, delegated to the frozen
`legacy_kernel.py` and compared on the same local fold.

The model retains FIT-only feature means/scales and quantile inducing features,
learned kernel length scales/amplitudes, and the learned target coordinate
`zIron = log(Iron/meanIron) - c * log(Time/meanTime)`. Query decoding uses
predicted latent Time, never query true Time. Iron and Time are both positive
exponential decodes, with the same bounded log predictions as the ancestor.

Four mechanisms are declared:

1. `gaussian_control`: actual old JointKernel, original 100-step inner trace or
   a specified fixed refit. A fixed refit physically removes selection arguments.
2. `student_joint`: unit-normal coefficient prior and Student-t likelihood on
   both latent coordinates. Five FIT-only IRLS normal solves approximate a MAP
   coefficient vector, followed by bounded Adam updates of FIT kernel/noise/c.
3. `wmape_decode`: initialize coefficients with legal FIT Gaussian normal solves,
   then jointly optimize coefficients, kernel features and c against a smooth
   approximation to two-target **original-unit WMAPE**. Each target denominator
   is its FIT sum of true values, not per-row percentage weighting. Charbonnier
   epsilon is 0.001 times the corresponding FIT mean; weak coefficient/kernel
   regularization remains. Its Gaussian initial solve is not its final objective.
4. `time_student`: Student-t MAP for Time, retaining the old Gaussian marginal
   objective for the coupled Iron coordinate. This isolates which likelihood
   changes; it does not silently freeze or copy deployed Iron predictions.

For Student-t scale s and fixed nu=4, the observation objective is
`log(s) + (nu+1)/2 * log(1 + residual^2/(nu*s^2))` (constants omitted).
Its coefficient gradient yields IRLS precision
`(nu+1)/(nu*s^2+residual^2)`. Each solve adds the identity coefficient-prior
precision. Precision updates are detached; Adam differentiates the weighted
normal solves and their actual declared objective. Only five IRLS iterations
are used, so convergence, global MAP optimality and exact marginalized evidence
are **not** claimed. This objective changes treatment of large residuals; it
does not assume all difficult examples are bad labels.

Primary likelihood source: Jylänki, Vanhatalo and Vehtari (2011),
[Robust Gaussian Process Regression with a Student-t Likelihood](https://www.jmlr.org/papers/volume12/jylanki11a/jylanki11a.pdf),
§2 gives the Student-t density and states that posterior/marginal inference is
not analytically tractable. Our bounded IRLS MAP implementation is our own
derived approximation, not that paper's EP implementation. Heavy-tailed
likelihood alone is not evidence of better competition WMAPE.

`create(cfg).fit(x,y,selection=None,fixed=None,seed=0)` returns selected steps,
curves and parameter count; `predict(x)` returns finite positive `(n,2)` arrays.
Only post-update internal selection metrics choose an epoch. Selection labels
never enter targets, a reference bank, optimizer or FIT preprocessing. With
`fixed` supplied the selection object is not read. The bounded maximum is 150
optimizer steps. No early result is called a submission candidate.

Curves include both training WMAPEs, selection score and train-selection gap,
FIT objective, c, coefficient norms, noise scales, latent residuals, precision
means and downweighted fractions. These are overfitting diagnostics, not an
irreducible noise floor or calibrated controller significance threshold.

Tiny engineering checks cover actual legacy-control equality, finite positive
predictions, pickle equality, FIT-only inducing coordinates, fixed-selection
perturbation isolation and precision reduction for large residuals. They do not
replace same-fold parent comparison or unseen evaluation. No external data,
weights or service is loaded; no model chooses graph/epoch using official scores.
