# FIT pair interpolation V27

Input/target vicinal-risk principle: https://arxiv.org/pdf/1710.09412, Section2.
Borrow the principle only. Actual implementation is own-FIT regression MAE,
fixed alpha1/uniform per-row coefficients, and same-spout-category partners.
The synthesized rows are algebraic supervision, not observed furnace events or
external data. Other physical feature constraints need not be preserved.

Warm branches start from audited seven own-FIT actual T2 expert states.
Let b_i be in-sample own-FIT T2 Time and r_i=y_i-b_i. Train the expert-change
function g_theta at mixed raw22 features against the convex mixture of r_i.
This is residual-map interpolation, NOT the complete T2 at virtual x. Recompute
expert product coordinates after mixing raw features, retain FIT expert scales,
freeze references. Real inference keeps actual rounded Product/restored T2
arithmetic and original Iron. Parent is explicitly in-sample, not OOF.

Actual ordinary V12 continue/expanded controls have16 epochs/256-row batches;
new risk keeps identical initialization/order/update count/lr.0003/decay.003.
Separate pair RNG does not change ordinary order. Endpoint lambda1 reconstructs
ordinary losses/gradients/updates exactly. Warm checkpoints0/2/4/8/12/16 only.
Independent raw22 uniform-GLU dual uses actual V25 initialization/capacity/
FIT normalization/120 exposures/lr.002/decay1e-4/entropy.001 and own completed
0/20/40/80/120 selection. Parent slots physically ignored by independent model.

Query/outer rows never supply labels, normalization or pair choices. Fixed
refit never consumes selection. Graph and checkpoint frozen before blindouter;
actual complete control trajectories and hashes pass before metric truth.
Official receipts and original689 excluded from risk/reward/epoch selection.
Finite Bayesian order uses only measured samefold inner feedback; grammar
exhaustion and observed replay are not learned stopping or demonstrated policy
improvement. Development folds reused and noise-floor not calibrated.
