Source and synthetic contracts only. No real labels/model/worker opened or run.

Worker interface:

    solve_bounded_lad(design, normalized_target, budget, weight=1.0, time_limit=45.0)

Solves weight * mean(abs(design @ beta - normalized_target)) under sumabs(beta) <= budget. budget must be a fixed scalar sumabs of the same lawful warm head, including bias, supplied independently of targets/inner selection. Neutral frozen-body and learned-body use the same budget/objective/coordinates. Primitive cannot validate the provenance of an externally supplied budget; caller must bind and verify warm feasibility. The physical wrapper solve(D, positive_y, warm_head, offset=0) verifies a supplied warm head and derives its budget directly.

Returns beta, prediction, objective, envelope_design_gradient[N,P], residual_sensitivity[N], certificate, full primal_vector and inequality/lower-bound/upper-bound marginals and slacks. sensitivity = lower residual marginal - upper residual marginal, includes weight/N; design envelope is sensitivity outer beta. Original raw coordinates remain intact; no SVD, deletion, normalization of columns or alternative head norm. Caller handles decoder scale (physical WMAPE requires weight=ys/mean(physical y) for normalized targets), executable head placement, float32 serving validation and proposal acceptance after re-solving.

Certificate checks solver success, raw physical/supplied-coordinate objective consistency, primal-dual gap, constraint feasibility, stationarity, inequality/bound complementarity, original-coordinate L1 budget and identity-column backmap. Identity backmap validates the supplied design only; it is not an original executable graph replay certificate. For nonsmooth/nonunique optima this is an optimal-dual envelope selection, not a classical implicit Hessian guarantee; every body proposal needs actual optimized-risk acceptance.

Synthetic runner makes one CPU/RAM admission check per invocation before importing numerical libraries; requires >=5.9 GiB and estimated >=2 spare logical CPUs, otherwise writes SOURCE_ONLY_RESOURCE_GATE and returns without waiting. Numerical calls use one thread. Full test result and current source hashes are in BOUNDED_CONTRACTS.json. Contracts cover warm feasibility/non-worsening, zero step, directional finite differences, actual reoptimized descent, duplicate/masked columns, raw scaled-dependent-column constraint inequivalence, zero budget, active budget and worker interface weight/sign. These are engineering contracts, not training or generalization evidence.
