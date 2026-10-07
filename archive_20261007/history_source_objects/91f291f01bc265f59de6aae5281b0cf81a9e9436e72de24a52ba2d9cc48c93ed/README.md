# parent_fold_warm_v1

This is a new, isolated prerequisite for `parent_oof_rebuild_v1`.  It trains
one warm E235 expert mechanism on an exact V18 inner fold (`train_idx` is 733
or 734 rows) and predicts the hold rows without supplying their targets to the
trainer.  The existing warm checkpoints are verified and used only as local
initialization artifacts; they are not claimed to be fold-fitted models.

`static_audit.py` must pass before running `fold_runner.py`.  The first run is
deliberately a two-epoch `dev0/fold0` smoke run for timing and state-integrity
checks.  It does not launch the remaining eight fold/world jobs.  The trainer
retains model, optimizer state, NumPy/Python/Torch RNG states, curves, and a
manifest with source/data hashes.  The sealed historical checkpoint files are
verified as recipe provenance only; their full-fit weights and preprocessing
are never loaded.  Each expert is initialized fresh from its source recipe,
seed, and fold-train rows. `hold_labels_supplied_to_training` is a hard false
gate.

The 20-thread contract is ten independent workers with two CPU threads each;
the one-job smoke run uses two effective threads by design, so it does not
burn nine duplicate experiments.  No GPU, query labels, outer/test labels,
official feedback, external data, or pretrained external weights are used.
