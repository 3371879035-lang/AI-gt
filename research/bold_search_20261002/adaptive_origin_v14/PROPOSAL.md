# Scale-conditioned neighborhood risk

Primary ASAM paper, Algorithm 1 p=2 and section3 stabilization:
https://proceedings.mlr.press/v139/kwon21b/kwon21b.pdf

Let T=diag(abs(w)+eta), eta=.01 fixed. The detached first-gradient
perturbation is delta=rho*T*T*g/||T*g|| with rho=.05 fixed, and the
second-point gradient updates exact restored weights using the same AdamW.
This is an ellipsoid in raw parameter coordinates; its normalized radius,
not raw L2 radius, is .05. Neither actual wall time nor predictive changes
are forced to equal Euclidean SAM. Original topology, field expansion and
hidden residual block are finite structural branches, not seeds or radii.

The actual V13 Euclidean SAM controls remain immutable. Compare their
predictions/checkpoints and all numerical curve fields exactly; elapsed
seconds necessarily differ between reruns and are explicitly excluded from
that numerical-trajectory check. Unchanged ordinary curves remain fully
exact. Strong actual T2/forest controls are mandatory.

GELU is not homogeneous. The paper's scale-symmetry guarantee does not
automatically apply to all transformations here, and eta also compromises
exact homogeneity. Initially zero routes are stabilized with eta rather
than frozen, but adaptive perturbations may still underexplore these routes.
The FIT gradient-group observation is a hypothesis, not proof of failure
cause or proof of a generalization gain.

The fixed finite16 macro epochs, lr.0003, weight decay.003, actual seven
same-FIT T2 parent formula, old Iron, preprocessing and target boundaries
are unchanged. All original689 and outer query labels remain out of the
controller and optimizer. Own-inner selects completed checkpoints before
blind outer. No external pretraining/data, network inference or test-label
reconstruction. Local Bayes orders only observed own-fold feedback and a
protected unseen topology. Related replay and exhausted grammar are not
proven policy self-improvement or learned stopping.
