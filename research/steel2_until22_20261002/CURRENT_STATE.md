# October 2 current verified state

Last verified UTC: 2026-10-01T19:43:03.848058+00:00 (Beijing UTC+8).

- Completed this session: 89 configuration-by-fold runs, 0 failed. These are reused development folds, not independent worlds.
- Current executor: 4 running, 3 queued, controller verified alive=True.
- First42 new runs: all below matching fit-local W07. REVIEW_01/02/03 explains the negatives and changed mechanisms.
- Warm member-learning batch: all9 completed. Corrected pooled control deltas +.001645/0/+.003939 point; separate-member supervision has mixed tiny results. This is weak local evidence, not a new official gain or a proven submission candidate. REVIEW_04 describes the plateau.
- Relation-context batch: all9 completed, all below W07. Pair values improve their geometry-only control across3 folds, and jointPC improves same-checkpoint K0 across3 folds. These mechanism gains do not offset their final W07 loss. REVIEW_05 binds curves and exact results.
- Batch6 all12 completed and reviewed in REVIEW_06: input reconstruction improves about67-68 percent, but pretraining beats its frozen random encoder control on only1/3 folds. All12 remain below W07. Freezing the encoder reduces residual-driven overfitting, but is not a new winning predictor. Diagonal metric and temperatures are still trainable; "frozen geometry" wording refers only to the encoder (ENCODER_FREEZE_CLARIFICATION).
- Batch7 all12 completed and reviewed in REVIEW_07. Absolute per-relation loss loses to pooled control on3/3 folds; train94.73-94.85/query94.32-94.66 also indicates a large representation gap. JointPC improves K0 on3/3 but remains below W07. Residual-pair deltas-.007029/+.005503/-.018812 are mixed, not a robust new candidate.
- Batch8 changes target supervision to a conditional histogram trained by exact CRPS and continuous median readout; typed field Attention acts within a row, with MLP-distribution and point-Attention controls and an independent absolute-target origin. Twelve frozen jobs; scores remain unknown until their actual evaluation. Histogram support/prior use only the current fit subset and are rebuilt on outer refit. This batch has no jointPC and no labeled memory.
- 53 focused engineering tests passed cumulatively before respective freezes. Latest7 check exact CRPS, median readout, rebuilt fit support, query population/label exclusion, real field Attention gradients, degenerate supports and bitwise save/load. Two earlier PC tests caught unsupported second derivatives; fixed before research training. Engineering success is not scientific gain.
- The owned idle controller was reloaded for projected peak-memory admission. No foreign process was signalled, no old directory or Git index/HEAD was modified. Live controller identity is stored in controller.json; do not rely on obsolete PID2840.
- Half-hour supervision: automation `2-22`. At22:00 hand over actual evidence/candidate packages; start no new training after22:00, finish active own tasks, then delete this automation. No competition upload is automatic.
- Official screenshot96.5134 is only archived; its exact artifact association remains unresolved here. It is not a local parent, calibration, training or policy reward input.
- Source and aggregate evidence branch: codex/steel2-until22-20261002. Raw data, row-level labels/predictions and weight packages are excluded.

Records: REVIEW_01/02/03/04/05/06/07, BATCH_01/02/03/04/05/06/07/08_PROPOSAL, NEXT_PROPOSAL, LOCAL_RESULTS_SUMMARY, INPUT_AUDIT, POLICY_STATE. Limited observed-node replay is scheduling evidence, not a full Dream-RSI/RRSI simulator.
