# FIT correction-function Jacobian risk

The learned-minus-frozen seven-expert smooth Time correction is differentiated
with respect to21 FIT-scaled continuous input coordinates. Add half its mean
squared derivative norm, lambda1 fixed, to original-unit MAE/FIT unit. Discrete
spout is held fixed. All original expert tensors, reference parameters and FIT
statistics are frozen; reference INPUT derivatives remain in the graph.

An exact local affine coordinate chart preserves the original raw values, with
derivative given by the frozen FIT scale. No numerical roundtrip substitutes for
historical coordinates. Bare MAE keeps the actual ordinary path; the additional
label-free FIT forward and double backward implement the new risk. Same FIT
rows, initialization and optimizer update count, with extra derivative work;
this is not equal computational cost. Lambda0 returns the actual ordinary
implementation unchanged. Affine/cubic/shared actual historical trajectories
must reproduce. Scalar functions are row-separable; no batch/query statistics.

Full inference retains Product round10 and oldIron. The penalty concerns only
the smooth correction, not the full rounded predictor, physical derivatives,
global Lipschitz guarantees or a full author method. No external weights/data,
query truth, official-score rewards or original689 exploration. Owninner selects
only completed checkpoints then freezes before blindouter. Reused dev folds and
uncalibrated noise floor remain. No risk-weight/seed/epoch/grid sweeps.
