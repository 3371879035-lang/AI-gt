# Typed expert choice as a new modeling origin

Frozen v2 evaluation showed that corrected-time consistency did not reliably beat
its actual previous same-fold local version. Plain paired sampling plus the legal
teacher level transferred better. The inner winners remained poor outer selectors.
Do not continue that failed recipe by changing epochs or seeds.

This new origin predicts a conditional convex mixture of the eight lawful teacher
outputs. Optional bias and target-conditioned predictive coding are separately
declared structural components. Expert Attention exchanges information among
identified expert tokens conditioned on raw covariates and actual teacher size,
instead of attending generically to all feature columns and emitting one residual.

The alternative supervision derives soft expert preference targets from only each
FIT row's true duration and its row-excluding teacher expert predictions. It changes
the supervised task rather than only the learning rate or capacity. Whether expert
preference generalizes is unknown; do not claim these targets make noise predictable.

Both origins keep paired sampling, without the failed corrected-time consistency
penalty. Query labels are excluded from the model and optimizer; inner selection
labels choose epoch and mix externally. Match the actual same-inner Product paired
mean baseline, not any official result. A selected zero mix is unchanged T2, not a
successful expert model.

Codex writes these new primitives from real negative/mixed feedback. The local
Bayesian surrogate then learns its own measured inner results and chooses subsequent
compositions in a declared 16-graph grammar, with mutated branch/batch/stop programs
replayed on actual known discovery trees. This is bounded structural search, not
the full paper or unrestricted autonomous code writing. Historical views are
correlated; the noise floor is uncalibrated. Outer and original confirmation data
are physically absent from the controller input. Freeze before future outer checks.
