# Converged robust conditional estimation V38

Primary mathematical reference:
https://proceedings.neurips.cc/paper/2019/file/9ce3c52fc54362e22053399d3181c638-Paper.pdf
Differentiable convex layers motivate optimality-condition differentiation.
This implementation is a custom Newton/Armijo solver and first-order IFT,
not that paper's ASA/cone canonicalization or the cvxpylayers package.

Valid negative evidence: V35 conditional L2 deletion, V36 disjoint label roles
and V37 encoder MAML have not produced consistent gains against actual samefold
strong T2/forest ancestors. V37 winner deltas -.062386/0/-.014445 are reused local
diagnostics. No official score is used. Changing seeds/ridge/steps is prohibited.
History includes LP RuleFit, finite IRLS, Laplace NLL and quantile posterior
decoders; those are not this end-to-end implicit conditional estimator. A narrow
source search is not proof of novelty in the complete history or literature.

For learned phi and normalized FIT target r, solve each output jointly over
coefficients: mean(sum(sqrt((phi W-r)^2+.01^2)))+.01/2 ||W||².
All coefficients including intercept are penalized. The Hessian is
phi.T diag(delta²/(e²+delta²)^1.5) phi/n + lambda I, positive definite.
Newton/Armijo stops only when max stationarity <=1e-9. Otherwise fail closed;
do not train with an invalid IFT derivative. The adjoint solves that Hessian,
including both design occurrences in the stationarity derivative. Six primitive
tests include both design/target gradcheck, outlier and mean-loss duplication.
This is smooth regularized absolute estimation, not exact L1 or an unregularized
conditional median. Only first-order IFT is implemented, not MAML second order.

Same random parameter allocation/init and120 whole-FIT updates compare L2,
robust stopped-supervised-feature-gradient, robust implicit gradient, and robust
implicit plus numeric-PC. All retain .01 reconstruction. The stopped control
has no supervised encoder gradient: it is an auxiliary-only representation
control, not equal active capacity. Implicit PC adds two latent energy steps,
not an extra head parameter sweep. AdamW.001, decay.0001, delta/lambda.01 fixed.
Basis is the actual V35 raw-plus-Transformer basis. No outside weights or data.
Time, dual lawful own-FIT row-excluded T2 residual and raw22 independent dual
origins. Time oldIron exact, direct ignores parent NaN slots.

Training fits the conditional head on ALL lawful FIT labels and learns features
from the same FIT MAE; this is not held-role risk or end-to-end label honesty.
V37 was episodic and adapted encoder parameters during conditioning; V38 does
neither. Its new question is the conditional estimating equation and its exact
implicit feature gradient. Units/preprocessing only FIT; query truth physically
absent. Query uses fixed saved encoder/coefficient state, never recalibrates or
adapts from query data/labels. Chunking is computation only.

Own-inner selects completed0/20/40/80/120, residual0=T2. Freeze graph/step before
label-blind outer refit. Fixed mode never touches selection. Six actual V37
episodic Time/direct full trajectories, six historical forests and actualT2
must reproduce before outer truth opens. Finite Bayesian ownfold feedback
orders three unseen PC origins; exhaustion is not learnedstop, equal replay
terminals are not policy benefit. All devfolds reused, related worlds and
uncalibrated noise floor explicit; original689 stays closed. Engineering gates,
nonzero gradients or converged heads are not evidence of score gain.
