# Factor-state representation and predictive coding, local research only

The actual measurement-energy search completed 24 evaluations. Only one graph
in dev2 improved its own stronger historical inner parent; dev0/dev1 remained
negative. The dev2 selected step was 100, and later training residual improved
while selection deteriorated. FIT-only expert error pair correlations are about
0.85--0.87. Common squared-error energy is about 86--87 percent. These are not
estimates of an irreducible noise floor.

This source changes the representation and inference state. Nine lawful teacher
predictions (the existing T2 aggregate plus eight constituent predictions) split
into a common mean and eight orthonormal Helmert differential coordinates. The
Time head learns the FIT truth minus that common mean. The optional covariance
whitening and all centering/scaling use only lawful FIT teacher views. Query
features or labels never fit those statistics.

The Product origin retains gated feature products. The Attention origin attends
over feature fields, rather than treating correlated expert predictions as an
independent error likelihood. Both use a 16-coordinate latent bottleneck. The PC
decoder receives only that latent state. Reconstruction energy refines the latent
state; the prediction head reads the result. Training uses the same fixed
feature masking exposure for PC and non-PC controls. No observed-input skip or
query target enters the decoder or optimizer.

Eight combinations comprise two families, centered/whitened differential
coordinates, and PC on/off. Four structural seeds are declared; a fold-local
Bayesian model absorbs actual inner outcomes and chooses unseen combinations and
executable branch/batch/stop policies. Replay outcomes come only from measured
trees. Small correlated replay views and an uncalibrated noise floor do not
establish a policy performance advantage or full paper reproduction.

The reward reference is the stronger actual same-fold ancestor among paired mean,
expert-v3 and measurement-v4. Source jobs, result hashes and prediction identity
are retained. Epoch/mix selection is exclusively own-fold inner selection.
Outer and original confirmation data are physically absent. Any later outer
refit freezes graph/epoch/mix first and uses strict target-blind inputs.

This is a hypothesis, not a submission improvement. Development folds are reused.
Official scores do not enter fitting, calibration, epoch selection or policy
reward. External data/weights/network, fake ID chronology, RL and manual row
corrections are prohibited. Dynamic CPU/RAM execution uses one thread per worker.
Freeze priority is 19:00, no new training after 19:30, and this task ends at 20:00
Beijing on 2026-10-01.
