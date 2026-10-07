# Explicit measurement-error predictive coding

The completed typed-expert v3 search had no winner above the actual paired-mean
parent in dev1. Its best models stayed close to uniform weights. Fitted-checkpoint
diagnostics found that removing the bias costs about 0.06176/0.01935/0.00700 local
points across the three inner folds, while disabling PC changes almost nothing.
Uniform weights actually improve dev0 and dev2 at those checkpoints. These are
diagnostics, not retrained architecture comparisons or submission candidates.

The generic decoder can explain observations using its feature state while largely
ignoring the target coordinate. This is a hypothesis motivated by tiny measured PC
inference effects, not a proof of the sole bottleneck. Do not solve it with larger
gates, more epochs, rank-loss parameter sweeps, or row-specific calibration.

New origin: treat each lawful teacher output as a noisy measurement of latent Time.
Learn conditional bias and noise for each expert from FIT truth and row-excluding
teacher predictions. Every observation has a fixed coefficient for the latent Time.
One head uses diagonal-plus-common correlated Gaussian noise and an exact energy
MAP readout. The other uses independent Laplace measurements and an exact weighted
median readout. Prior and bias/noise supervision are FIT-only. Condition-only and
observed-contrast decoders explicitly test the feature shortcut, with a typed expert
Attention alternative.

Neither covariance nor error scales are fit to query labels. Inner selection labels
stay outside the model/optimizer and only select epochs/mixes. Match the stronger
actual same-inner paired-mean and v3 ancestor, with both source artifacts recorded.
No official result is reward. Model-estimated observation noise is not a calibrated
noise floor for the research controller.

Codex supplies these new primitives from actual failure evidence; local Bayesian
feedback and real-tree policy replay choose compositions in an eight-graph grammar.
Historical views are correlated. Replay has the same maximum probe budget, but
actual counts may differ when a stop policy stops earlier. This is bounded model
and policy evolution, not unrestricted source writing or the full published system.
All outer and original confirmation targets remain outside search.
