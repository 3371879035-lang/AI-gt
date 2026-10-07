# Actor decision: cross-fitted noise-weighted E235 coupling

CJ-OM completed strict K=4 cross-fitting but worsened two of three held folds (mean Time delta -0.0003338343), so another output residual or gate is rejected. The next admitted mechanism changes the training measure of the frozen E235 Time coupling: use row-excluded OOF residuals to assign one fixed Huber reliability weight per outer-train row, then train the coupling once with those weights. Iron, bodies, coupling initialization, optimizer budget, and source remain frozen.

The weight is `min(1, 1.345*MAD/(abs(r)+1e-6))`, normalized to mean 1. This is a declared Huber convention, not a sweep. Original 689 rows, outer-valid labels, test inputs, official scores, and historical predictions are excluded. The line is accepted only if at least two of three outer folds improve and aggregate gain is at least 0.000128; otherwise no ZIP and no rescue sweep.
