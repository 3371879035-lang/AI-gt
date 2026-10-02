# Finite posterior additive trees

Source method: [BART](https://arxiv.org/abs/0806.3286), equations 4-18 and
sections 2.2/3.1/3.2. This is a local finite approximation, not the author code.
Only official FIT rows and own-FIT lawful T2 offsets are used.

Replace fixed point coefficients by a posterior bank of additive tree functions.
For each tree, subtract the other trees from FIT target, integrate Gaussian leaf
means, propose a grow/prune topology move, use its explicit reverse probability,
draw conditional leaves, and update variance from its inverse-chi-square full
conditional. No optimization or chain generation uses query or selection labels.

Prespecified compute budget: 50 trees, 64 burn-in sweeps, 64 retained draws,
one retained draw per two subsequent sweeps, maximum depth 4, minimum FIT leaf
support 16, and at most 16 FIT-only cut candidates per field. Priors alpha .95,
beta 2, leaf k 2, variance nu 3 and q .9. Center/width and variance calibration
are FIT-only. The original paper's default 200 trees and unbounded topology
are not claimed: tree prior is truncated by depth/support, split prior is
uniform on feasible cut pairs, and MH uses grow/prune only. Detailed balance
holds for the declared finite target, not the full author posterior.

Time target is raw Time minus legal row-excluded FIT T2 Time, with own-FIT query
T2 Time as output offset; original Iron is preserved. Raw22 direct dual ignores
both parent slots. Gaussian conditional mean modeling does not guarantee
conditional-median correctness or better WMAPE.

Compare posterior mean to the final function from the exact same actual chain.
The topology-fixed branch shares the actual burn-in state and thereafter samples
only leaves and variance. Predictive median solves the full Gaussian-mixture CDF,
not the median of latent function samples. All budgets are fixed before metrics.
Only zero or one fully completed bank can be chosen on own-inner data, then
graph/step/decoder freezes before label-blind outer refit. No query-dependent
weights, corrective row edits, or official-score reward.

Finite dependent draws and acceptance/autocorrelation diagnostics do not prove
convergence. Posterior noise variance is a model assumption, not an empirically
established irreducible noise floor. Development folds have already been reused;
original689 confirmation remains outside exploration. Saved banks are private
model weights; publish only source and aggregate evidence.

Initially protected actual strong controls, Time same-chain mean/last and raw22 direct mean. Own-inner finite feedback ranks fixed topology and predictive-median branches; no official or outer reward.
