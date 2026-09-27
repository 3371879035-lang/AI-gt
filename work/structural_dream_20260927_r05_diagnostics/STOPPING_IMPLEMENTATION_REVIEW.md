# R05 stopping implementation review

Reviewed `work/structural_dream_20260927_r05_stopping/neural.py` and `tests/test_stopping.py` read-only while the global batch is running. No frozen file was modified and no additional training was launched.

The implementation matches the predeclared experiment:

- Each expert uses one fixed model seed. Every `_stage` resets torch RNG and creates its minibatch RNG from that same seed.
- Only the internal split seed changes: expert seed, seed + 100003, seed + 200006.
- Each internal stage fits feature preprocessing, target coordinate statistics, model parameters, and any applicable teacher exclusively on its own internal training rows. Stopping labels determine that stage's best epoch only.
- The selected epoch is the median of the three integer epoch counts. It does not pick the partition with the lowest observed loss.
- One fresh full-training stage uses that median epoch. Outer evaluation features enter only this final stage's inference path, and outer labels are not an API input.
- The one-partition mode preserves the previous algorithm. The existing recorded six-test receipt includes exact prediction/inner-curve equivalence, perturbation of outer evaluation features leaving fitting/epoch choices unchanged, split disjointness/coverage, and median/full-refit bookkeeping.

Caveats and reporting requirements:

- Reusing the same RNG across different training subsets does not make the fitted inner models identical; preprocessing and row membership intentionally differ. It isolates initialization and relative minibatch order, not all stochastic effects.
- Three internal fits reuse/overlap training observations. They are not independent external validation sets.
- The generic r05 audit initially plotted only `learner.inner`, the first split. The actual median epoch is `selected_epoch`, its constituents are `inner_stop_epochs`, and all curves are in `inner_stop_curves`. Reports should show these rather than implicitly attribute the median strategy to the first curve.
- A majority of noisy stopping splits can still select the wrong duration. Score superiority must come from matched outer-development comparisons, not this implementation audit.

At the audit snapshot the scheduler had 6 of 60 jobs completed; no full three-fold branch was complete. The read-only reviewer did not poll in a waiting loop.
