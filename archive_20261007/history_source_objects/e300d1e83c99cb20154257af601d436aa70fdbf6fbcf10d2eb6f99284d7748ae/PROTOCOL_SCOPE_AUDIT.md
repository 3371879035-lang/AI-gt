# Honest scope of local comparisons

The first and second stages used a Bayesian policy pooled over the three inner
development folds, and selected a common graph family by their mean inner score.
Those folds' row sets overlap. A row in one outer development fold can be an
inner-selection row in another. Consequently these stages' graph-selection
process is **not strict independent nested validation**, even though each worker
physically lacked its own outer query labels and fitted only its own FIT rows.

Their actual metrics and negative findings are retained as reused-development
diagnostics. They are not pristine generalization evidence, not standalone
submission improvement claims, and not an estimate of an official score. This
does not involve official test labels: no hidden competition target, external
data or online evaluation entered any fit or policy.

The third source version changes the controller as well as the model:

- Each fold's Bayesian policy consumes **only its own inner job outcomes**.
- Each fold freezes its graph and epoch **only from its own inner outcomes**.
- Perturbing other-fold rewards by an arbitrarily large value leaves that fold's
  policy exactly unchanged; this engineering check passed before launch.
- Outer labels remain physically missing from training/refit/inference payloads.
- Cross-view replay is a completed-history diagnostic and never feeds the actual
  control policy. Related histories are disclosed rather than called independent.

Codex has seen previous development results and designed the new mechanism from
them. Therefore even the corrected third stage uses historically reused data and
cannot be described as an untouched confirmation. The original689 historical
confirmation subset does not enter this session's active inner controllers.

The latest C063 official receipt is stored separately and never used as a fit
label, numerical calibration, epoch decision, controller reward or local parent.
