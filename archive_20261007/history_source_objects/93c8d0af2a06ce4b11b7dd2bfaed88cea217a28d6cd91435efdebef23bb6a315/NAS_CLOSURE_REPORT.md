# NAS closure (read-only)

All three frozen arms have complete local score files and passing PRE_METRIC_GATE/saved-decoder bridges. No retraining, selection change, or candidate packaging was performed.

- **L_PT**: 12 checkpoints; best held-query local score **96.084676** at step 1500; best FIT **96.642093** at step 1500; query minus FIT at that point **−0.557416**.
- **STATIC**: 13 checkpoints; best held-query local score **95.839059** at step 750; best FIT **96.447093** at step 2000.
- **RANDOM**: 13 checkpoints; best held-query local score **94.579940** at step 500; best FIT **95.158357** at step 2500.

On this single repeat_f0_inner held query, L_PT is better than STATIC and RANDOM at steps 100–1500 (largest margins +0.443371 versus STATIC at step 350 and +1.718677 versus RANDOM at step 1000). It is slightly worse than STATIC at steps 10, 25, and 2000. L_PT falls from 96.084676 at step 1500 to 95.712744 at step 2000 while FIT remains 96.314268, indicating late overfit/selection instability on this proxy. This is evidence of a single-split hard-graph signal, not a cross-fold or official improvement.

All three PRE_METRIC_GATE files pass and bind exact saved decoder/state audits, checkpoint hashes, and prediction hashes. The result is not a submission candidate and cannot establish superiority to the strong parent.
