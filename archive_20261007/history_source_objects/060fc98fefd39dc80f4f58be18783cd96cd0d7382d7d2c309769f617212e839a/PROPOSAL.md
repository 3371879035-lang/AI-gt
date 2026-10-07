# Function-preserving hidden nonlinear edges

At each locally trained own-FIT expert hidden affine map, insert learned spline
edge residuals before the original GELU. All original tensors and seven references
remain frozen. FIT latent ranges and finite [constant,linear] projection are fixed;
zero coefficients start at the actual full restored T2 function. Degree1/six
intervals and degree3/four intervals both have seven coordinates. A shared-input
cubic function transported through the original W0 is a lower-capacity control;
it differs from independent outgoing-edge functions, not just another seed.

Raw clamped spline tails are constant; after FIT projection the residual basis has
affine tails. Orthogonality is only to the declared FIT finite linear span. This
is an adaptation inspired by KAN, retaining GELU and the old affine path, not the
complete author method or a raw-field spline embedding under a new name.

Original-unit FIT MAE, same16 epochs/AdamW .0003/.003/batch256 are fixed. Own-inner
selects only completed checkpoints before blind outer refit. Actual V41 affine
and V12 ordinary full trajectories, forest and T2 controls gate metric truth.
Neural FIT parent is in-sample own-FIT, not OOF; forest controls are actual OOF.
No query truth, external data/weights or official-score reward. Reused development
folds, finite grammar and uncalibrated noise floor remain limitations. More spline
parameters can overfit; this engineering preparation is not a score result.
