# October 2 current verified state

Last verified UTC: 2026-10-01T18:52:25.605035+00:00 (Beijing UTC+8).

- Completed this session: 72 configuration-by-fold runs, 0 failed. These are reused development folds, not independent worlds.
- Current executor: 0 running, 0 queued, controller verified alive=True.
- First42 new runs: all below matching fit-local W07. REVIEW_01/02/03 explains the negatives and changed mechanisms.
- Warm member-learning batch: all9 completed. Corrected pooled control deltas +.001645/0/+.003939 point; separate-member supervision has mixed tiny results. This is weak local evidence, not a new official gain or a proven submission candidate. REVIEW_04 describes the plateau.
- Relation-context batch: all9 completed, all below W07. Pair values improve their geometry-only control across3 folds, and jointPC improves same-checkpoint K0 across3 folds. These mechanism gains do not offset their final W07 loss. REVIEW_05 binds curves and exact results.
- NEXT_PROPOSAL was implemented after REVIEW_05. Batch6 comprises E221 fit-only masked pretraining with frozen encoder, E222 pretraining with adapted encoder+jointPC, E223 frozen random encoder control, E224 adapted pretrained encoder withoutPC: 4 configurations x3 folds,12 frozen jobs. Only actual result files establish outcomes; see live counts above and LOCAL_RESULTS_SUMMARY. Fixed pretraining is repeated on each current fit subset, never query inputs.
-40 focused engineering tests passed cumulatively before respective mechanism freezes. Six new tests cover complete field-group hiding, actual fit-only representation learning/freezing, random control, query-independent pretraining, PC save/load and fixed-refit label contract. Two earlier PC tests caught unsupported second derivatives; fixed before research training. No failed draft was used as a scientific score.
- The owned idle controller was reloaded for projected peak-memory admission. No foreign process was signalled, no old directory or Git index/HEAD was modified. Live controller identity is stored in controller.json; do not rely on obsolete PID2840.
- Half-hour supervision: automation `2-22`. At22:00 hand over actual evidence/candidate packages; start no new training after22:00, finish active own tasks, then delete this automation. No competition upload is automatic.
- Official screenshot96.5134 is only archived; its exact artifact association remains unresolved here. It is not a local parent, calibration, training or policy reward input.
- Source and aggregate evidence branch: codex/steel2-until22-20261002. Raw data, row-level labels/predictions and weight packages are excluded.

Records: REVIEW_01/02/03/04/05, BATCH_01/02/03/04/05/06_PROPOSAL, NEXT_PROPOSAL, LOCAL_RESULTS_SUMMARY, INPUT_AUDIT, POLICY_STATE. Limited observed-node replay is scheduling evidence, not a full Dream-RSI/RRSI simulator.
