# Joint latent kernel evidence from actual fourth-stage measurements

The fourth version completed15 inner jobs and3 outer refits. Its selected
two-target kernel had mean local score change -0.318655 against actual T2.
An IMQ pair kernel substantially improved the additive kernel control but still
had an Iron deficit on all inner folds. Time alone improved slightly on dev1
and was near/slightly below T2 on dev2. That motivates a genuinely joint decoder,
not claiming the independent kernel as a new champion.

The fifth version changes both the supervised coordinates and the likelihood:

    z_I = log(I / mean_I) - c(x) * log(T / mean_T)
    z_T = log(T / mean_T)

The target transformation has unit determinant. FIT marginal evidence optimizes
the two latent functions and either a constant learned coupling or a small
feature-dependent coupling. Iron is decoded using predicted z_T at inference.
Only FIT training Time is allowed in the training target transformation. No real
query Time, hidden label or platform response is used in inference.

Fixed-coupling and independent controls isolate the new learning mechanism.
The independent control must exactly replay the actual fourth-stage IMQ graph
on matching inner and outer FIT/query scope. The verifier checks this before
reporting a matched parent-child change. T2 and official receipts stay distinct.

Each fold's Bayesian policy consumes its own actual inner outcomes and chooses
two new structural branches out of three possibilities: conditional coupling,
third-order latent kernel, and a different kernel geometry. It does not rotate
seeds or extend the earlier failed density network. After each fold freezes its
graph and epoch, workers refit without query labels. The development sets remain
historically reused; this is not independent confirmation or a guaranteed score.
