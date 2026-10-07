# Sequential feature attention V25

From-scratch adaptation of TabNet (https://arxiv.org/pdf/1908.07442, pp.3-5/Fig.4).
Three sample-conditioned sparsemax masks use preceding feature-transformer state.
Reuse branch multiplies the prior by gamma-mask, gamma=1.5. Shared two GLUs and
two private GLUs per step process masked standardized raw fields. Sum ReLU
decision states, then zero-initialized linear output. Width32, decision16.

Uniform, sparse no-reuse, and sparse reuse share actual initialization and budget
within each origin. Fixed 120 fullbatch FIT AdamW steps, lr.002, decay1e-4;
MAE normalized by FIT target means + .001 mean mask entropy. Checkpoints
0/20/40/80/120 only own inner chooses. Uniform entropy constant; attention
parameters registered identically but unused by the uniform branch.

Adaptations: FIT standardization and row-wise LayerNorm rather than paper
BatchNorm/ghost-BN; MAE rather than paper MSE. Small fixed capacity, float64,
one CPU thread. This is not complete author TabNet nor pretrained TabPFN.
Raw22 independent direct dual ignores parent slots. Time residual uses legal
row-excluded FIT T2 and same-FIT query T2 only as offset; original Iron exact.
Frozen refit never touches selection. Query rows do not supply any normalization
statistics or targets. Own-inner graph/epoch freeze precedes blind outer metrics.
Source/private weights/events bound by hashes. Reused development folds and
uncalibrated noise floor remain limitations. Finite Bayesian scheduling changes
branch order from real own-inner feedback; no arbitrary-source self-research,
no proved policy improvement or learned stop, no official scores as reward.
