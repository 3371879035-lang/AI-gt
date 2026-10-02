# Whole-support differentiable representation learning V35

Primary mechanisms: https://arxiv.org/html/1805.08136v3 section3.1/3.2,
https://github.com/bertinetto/r2d2; fixed-penalty deletion identity/PRESS:
https://pages.stat.wisc.edu/~wahba/stat860/pdf1/golub.heath.wahba.pdf.
This is our regression adaptation, not either authors' full system, not original
TabPFN-2.5 or external prior pretraining. No outside weights/data.

The project already has differentiable bayes_global/spline and local posterior
solvers, including FIT support episodes. They are not new. V35 changes the risk
to exact conditional prediction-head deletion using ALL this FIT's support,
and differentiates both the support solve and leverage correction into a feature
Transformer. Narrow audit found no all-FIT analytic head-deletion training here.
This is not a claim of project-wide first use of meta-learning or Attention.

Seven grouped numerical3-field embeddings, category, CLS, two32-D/4head feature
blocks. Head basis includes intercept, raw normalized21, FIT categories, and
32 learned coordinates. All FIT rows form support. W=(Phi'Phi+n*.01 I)^-1Phi'R.
Penalty also applies to intercept; double precision solve. h_i=phi_i'A^-1phi_i,
deleted prediction=(Phi W-h_i R_i)/(1-h_i). Fixed basis and n*.01 penalty make
this exactly the delete-one refit, not a re-scaled n-1 objective or exact-L1.

Conditional deletion only: feature representation, FIT normalization, target
units and upstream legal OOF teachers have been trained using other FIT labels.
This is neither independent validation nor end-to-end teacher label-role honesty.
Repeatedly optimizing deleted risk can itself overfit; own-inner freeze then blind
outer and actual same-fold strong history remain required. Outer/query IDs absent
from all FIT/teachers; no querytruth in worker/model/optimizer/inference.

Three origins: lawful T2 Time residual, lawful T2 both-target residual, independent
raw22 dual. This reopens Iron learning instead of leaving it fixed in every new
line. Time preserves oldIron exactly; independent raw22 ignores NaN parent slots.
Residual checkpoint0 is exactT2; any positive checkpoint adapts from full support.
Direct checkpoint0 is initial fixed-feature full-support ridge, not T2 inheritance.
No mix tuning. Query inference uses frozen FIT basis and coefficients; no query
labels, no query-batch statistics, no learned row chronology or test reverse.

Fixed random basis/control, ordinary in-sample risk, analytic deleted risk,
deleted-risk numeric PC. Same tensors/init, fixed ridge .01, lr.001/decay.0001.
Fixed basis is one static solve and no representation training, explicitly not an
equal active training budget. Ordinary/deleted/PC get400 WHOLE-FIT updates with
completed0/50/100/200/400 selection. No early-stop epoch sweep. Every step uses
all FIT rows and differentiated solve, unlike small32-query/96-support episodes.
All share .01 numeric reconstruction; PC2 steps is only differentiated latent
initialization, not extra targets. No outside or synthetic foundation tasks.

Own-fold finite Bayesian actual inner feedback ranks the three unseen PC origins.
Actual V30 controls and T2/forest matched same-fold/source recipes must reproduce.
Replay uses observed arms only; exhaustion is not learned stop, same terminals
not policy gain; dev folds reused/related worlds/noise floor uncalibrated.
No official96.53, independent final confirmation, or submission benefit claimed.
