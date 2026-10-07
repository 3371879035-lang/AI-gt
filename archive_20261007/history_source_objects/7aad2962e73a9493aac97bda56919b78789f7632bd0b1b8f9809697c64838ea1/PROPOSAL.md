# Shared field posterior (finite research only)

Borrow splitting proportions from Linero/Yang SBART section2.3 eq3 and Algorithm1 step7:
https://arxiv.org/abs/1707.09461 . This is not the full authors implementation.

Fixed tau=.1 logistic soft paths and full correlated Gaussian leaf conditional/marginal
remain exactly the V21 components. Current ensemble shares one field probability s.
For supported fields F and n_j feasible cuts, each cut receives s_j/(sum_F s * n_j).
The conditional is Dir(s;currentcounts+.25) times product_nodes 1/sum_F s.
An independent Dir(currentcounts+.25) proposal receives the exact MH ratio
sum_nodes(log Z_F(old)-log Z_F(new)). Count only current nodes, never retained draws.
Topology grow/prune uses the same weighted conditional prior and correct reverse q.
Uniform-field differs from old uniform-cut-pair, so both controls remain explicit.
Uniform and shared treatments use identical actual uniform-field burn states;
shared probabilities begin updating only afterwards. Same sweeps are not same
likelihood evaluations or posterior priors. Dirichlet alpha=.25 is fixed, no grid.

Own inner selection is only zero or one complete finite bank. Graph/step/decoder
freeze before label-blind outer, query labels absent from training/inference;
raw22 direct ignores T2 slots; residual oldIron remains exact. Original689 sealed,
development folds reused, official scores excluded. Local finite Bayesian feedback
ranks three unseen branches from actual ownfold inner outcomes; replay only observed
arms, not full arbitrary source RSI, no learned-stop/independent-world/noise-floor claim.
Finite chain has no convergence guarantee; field mass is not causal importance.
Do not publish private cuts, leaf weights, probabilities, row arrays or model files.

Protect actual soft, uniform-field Time/direct and historical strong controls. Ownfold actual Bayesian feedback selects shared-Time/direct/last unseen branches.
