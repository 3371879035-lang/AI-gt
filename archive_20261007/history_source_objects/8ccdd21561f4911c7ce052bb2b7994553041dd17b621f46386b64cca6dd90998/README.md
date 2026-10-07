# WMAPE-aligned identity residual line

This is a genuinely different training mechanism from strict_program_dream_v12-v17. It keeps the fit-only/query-only capsule contract and realized-history replay controller, but changes the predictor objective and parameterization:

- The old line optimizes SmoothL1 on log residuals with a hard +/-0.03 log correction. Fit residuals reach approximately +/-0.17, so the old head clips the target before it can learn.
- This line appends FIT-standardized parent log predictions to the DAG features, initializes the final correction layer to zero (exact parent identity at step zero), and permits a predeclared +/-0.18 log correction.
- Training directly minimizes the two column-normalized physical L1 terms used by WMAPE, with a small correction-size penalty. It does not use query labels or official feedback.
- A candidate is still research-only unless all three local outer worlds improve both columns. No ZIP is produced by this line itself.

Run static and dry audits before any CPU or GPU launch. Do not infer an official score from inner history.
