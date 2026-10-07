# Trustgate v1 reflection

The row-wise gate branch completed all three local dev worlds and every selected segment had negative dual-target gain. Final local outer gains were negative in all worlds: iorn about -0.000416 to -0.000579 and time about -0.000678 to -0.001220. No submission package was made.

The failure is causal to the mechanism. The gate sees the same small FIT fold used to fit its correction, so it can learn fit residual patterns without an independent signal that the same rows will be corrected on a held-out world. Zero initialization and a finite bound protect the initial parent but do not prevent a later global feature rule from shifting both columns under drift. Aggregate physical WMAPE and a mean gate penalty do not enforce row-level benefit.

This rules out another global correction head, another gate/bound sweep, and another width/step sweep in this family. The next structural branch should use cross-fitted residual prototypes or local robust ridge with uncertainty shrinkage: residuals come only from parent OOF predictions and FIT labels, alpha/trust radius is learned on the training folds, and query labels remain absent. It must pass all three dual-target local gates before any official candidate is considered.
