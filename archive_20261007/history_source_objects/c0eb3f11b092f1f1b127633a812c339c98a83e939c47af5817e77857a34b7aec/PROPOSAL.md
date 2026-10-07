# Matrix-gradient geometry for locally trained T2

Use the same unrestricted frozen-base hidden matrices as actual V41 full_delta.
Only the training metric changes: diagonal AdaGrad, online left/right Shampoo
inverse fourth roots, or per-field matrix directions grafted to the diagonal
norm. All seven original tensors/references/statistics remain immutable and the
complete T2 restored Product-round10 formula/old Iron are retained. There is no
external pretrained model, query target, online inference or external data.

Matrix epsilon1e-12/diagonal epsilon1e-8/eta0.0003 and sixteen epochs are fixed;
no momentum, EMA or additional decay. Fields are separate2D blocks, accumulated
and eigensolved in float64. Spectral/nonfinite checks fail closed. This is an
adaptation of the Shampoo matrix equation, not its distributed implementation,
an exact Hessian/Fisher or a nonconvex convergence guarantee. Same actual V41
AdamW full trajectories and strong T2/forest controls are required before blind
outer truth. Own-inner selects only completed checkpoints; selected parameter
and optimizer states are restored together. Query inference never updates the
metric. Reused dev folds/related finite replay views/noise-floor limits remain.
The neural FIT parent is in-sample own-FIT, not OOF; forest controls use actual
row-excluded OOF. Finite grammar exhaustion is not learned stopping.
