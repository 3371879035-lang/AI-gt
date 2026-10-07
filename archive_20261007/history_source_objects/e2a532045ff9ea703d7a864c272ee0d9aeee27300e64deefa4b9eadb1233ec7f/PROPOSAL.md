# New mechanisms from actual first-phase negative evidence

First phase completed 27 inner measurements and 15 distinct blind outer refits. TabM's own-control improvement did not transfer above matched T2; later training increased training fit while selection worsened. RFM improved its weaker fixed control but remained below T2, and full AGOP often fell back to the initial geometry. Student-t variants did not beat the actual Gaussian joint kernel.

1. GrowNet-inspired functional growth starts from the actual FIT GP and learns successive shallow representations, then tests global corrective optimization of previously learned functions. Stage0 and actual stagewise parents are retained. Fixed means growth stages, not epoch; all per-stage periods are frozen.
2. Cross-fitted RFM learns geometry from gradients at rows unseen by three independently trained support teachers. Teacher normalization, means and recursive geometry exclude held labels. Shared and task-specific geometry are genuinely different alternatives; the stronger historical F_diagonal is the exact control.
3. Original-unit decoded WMAPE kernel supervision is still unmeasured. Test it once against the exact Gaussian parent; no repeated Student-t/ridge/seed sweep.

Each fold's Bayesian controller absorbs only its own actual inner results and selects one previously unmeasured GrowNet/RFM branch. This is a bounded grammar and one feedback generation, not complete Dream-RSI/RRSI or arbitrary source-code self-research. Outer graph/stage/iteration is frozen before label-blind refits. Reused development folds are diagnostic, official scores never reward. Original 689 confirmation is excluded. New deployable candidates require actual full training, 322-row export and independent frozen-model reproduction.
