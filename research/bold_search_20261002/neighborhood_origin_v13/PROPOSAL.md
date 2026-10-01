# Fixed-neighborhood training risk on actual T2 neural states

Primary method: Foret et al., SAM, https://arxiv.org/abs/2010.01412,
equations (2), (3) and Algorithm 1. For p=2 the perturbation is
rho * first FIT gradient / its L2 norm. The second gradient is evaluated at
that detached perturbation, parameters are restored from exact copies, and
AdamW takes the update. This is the first-order approximation, not an exact
inner maximization, a second-order optimizer or a generalization guarantee.

The fixed radius is .05. It was fixed in the causal proposal before training;
there is no radius/seed/epoch search. The loss remains original-unit Time MAE,
divided by FIT mean Time, with the same lr .0003 and weight decay .003 as V12.
There is no batch normalization or dropout, so no hidden running-state changes
between the two passes. Frozen reference experts, preprocessing and fixed
T2 terms are not perturbed. Query labels never enter the closure or optimizer.

Both original and expanded field-state topologies start at the exact audited
own-FIT T2 function. The unchanged V12 ordinary-risk source supplies paired
controls. A separate two-ordinary-updates-per-minibatch control has the same
two FIT forward/backward exposures, but two AdamW updates instead of one;
macro epochs therefore are not identical optimizer budgets or exact wall time.
Report the counters and measured elapsed time. No extra seed or epoch sweep.

Own inner selection freezes the completed checkpoint before a fresh own-FIT
blind outer refit. Same source/data/capsule hashes and actual historical
control predictions/IDs/checkpoint/full curves must pass before outer labels
are read in a separate metric process. Keep original Iron predictions exact.
The original689 and official scores are not rewards. Development folds have
been reused. The original parent FIT curve is in-sample, not OOF.

Codex introduces the mechanism from actual negative V12 evidence; a local
Bayesian model uses its own fold's actual inner feedback to order the two
unseen exposure controls. Finite grammar exhaustion ends the search; this
does not demonstrate learned stopping or a complete Dream-RSI/RRSI system.
Only observed arms are replayed; worlds are related and the noise floor is
uncalibrated. Raw parameter neighborhoods depend on topology and scaling.
The preceding FIT neighbor probe is not proof of the cause of poor transfer.

No ASAM is included in this phase: the scale-aware geometry is a different
method, not a renamed untested option. All models train locally on official
data, with no external weights or data and no competition upload.


All six contexts reuse independently verified V12 own-FIT capsules/data without new target reads. Inner actual ordinary controls must reproduce full trajectories before any outer metric truth access. Two additional exposure controls are ordered using the local model's own-fold SAM feedback, not external score or outer feedback.
