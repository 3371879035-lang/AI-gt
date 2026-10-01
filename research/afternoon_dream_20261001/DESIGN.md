# Afternoon T2 reliability and residual-context research

This session ends at 20:00 Beijing on 2026-10-01. It preserves the submitted
T2 model and all earlier sessions. All numerical progress is local only.

## Feedback motivating the mechanisms

Previous three-seed Product/expert-contrast/sign-magnitude/PC checks produced
development-fold means of -0.0001924, +0.0118452 and +0.0071312 competition
score points against matched cold T2, not official receipts. This is modest
and heterogeneous. Feature Attention and kernel inner winners regressed on
reused outer development checks. Increasing network depth alone is unsupported.

1. **Teacher-size supervision**: augment true FIT-only residual targets with
   separately trained 2-fold and 5-fold T2 teachers. Compare augmentation alone
   with teacher FIT-count conditioning. This tests a teacher-distribution
   mismatch hypothesis rather than claiming it is already the bottleneck.
2. **Residual context**: cross-row attention consumes support expert contrasts
   and support-only OOF residuals; a nonparametric context kernel is a control.
   Each training episode has a query partition excluded from every teacher fit
   forming its context memory. These are nested training episodes, not external
   pretrained contexts. Feature attention and target-conditioned predictive
   coding remain available as orthogonal mechanisms.
3. **Matched historical control**: repeat exactly the earlier Product-PC
   training recipe, same seed and nested split, and check equivalent behavior.

Only existing official training partitions are used. Query labels appear in
search selection and episode supervised losses, never in inference, teacher
inputs or that episode's context. IDs are join/exclusion keys, not ordered time.
Every dataset and frozen worker source has a SHA-256 contract. Old teacher
artifacts are audited/reused; new teacher fits are cold scratch fits.

## Two cooperating research roles

Codex adds and tests source-level mechanisms and diagnoses real curves on
half-hour supervision. The local Bayesian surrogate uses only its own fold's
observed inner results to compose unseen structural graphs. A finite policy
DSL mutates branching/batching/stopping instructions and replays only known
discovery-tree outcomes. Parent edges, edits, nonzero failure outcomes and
pruning-to-parent are retained. This is a bounded implementation inspired by
Dream-RSI/RRSI; it is not unrestricted source-writing by a local LLM and does
not claim the complete paper algorithm. Evaluator noise is not yet calibrated.

No external weights/data, synthetic pretraining, RL, paid API, cloud GPU or
competition auto-upload. Worker threads are one; parallel processes follow
current memory and CPU. At grammar exhaustion the daemon waits coarsely for
supervision; the supervisor may add a genuinely new frozen mechanism/version.
19:00 freezes candidates, 19:30 closes new training, 20:00 ends the session.

Reused inner/outer development partitions are explicitly exploratory. A new
inner maximum is not a deployment recommendation. Frozen matched outer checks,
noise and appropriate untouched confirmation are required before a candidate
is described as submission-ready. A deadline can end with no new candidate.
