# Frozen hidden-matrix factor adaptation

Use only lawful own-FIT seven-expert checkpoints. Freeze all existing tensors
and fit hidden-matrix increments: full_delta, fixed-A B-only, or learned A/B.
Factors have rank2/alpha2, Gaussian A, zero B. The original [field,in,out]
matrix receives transpose(B@A). Heads, input/product coordinates, biases and
log_center remain frozen. Existing nonlinear functions and full Product-round10
T2 restoration remain unchanged. This is not an external pretrained model.

Actual ordinary V12 full continuation, expand and hidden-block histories are
immutable controls. All initial complete functions match; active parameter
capacity differs and is reported.16 epochs/actual batch risk is fixed, no rank,
alpha, seed, lr or epoch sweep. Own-inner selects completed checkpoints then
freezes for blind refit. A small rank may underfit; it does not prove a noise
floor or a generalization benefit. Reused dev folds and finite related replay
views are explicit. The warm FIT parent is in-sample, not OOF; forest controls
use lawful row-excluded OOF. Old Iron is retained. No query truth, external
data/weights, test reverse engineering, online inference, RL or official reward.
