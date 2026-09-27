# R22 research decisions

1. The previous R20/R21 report explicitly proposed auditing the mismatch between
   expert-alone and final-mixture objectives. User approved continuing. Searched
   recent source and reports: existing fusion/gating/OOF residual work does not
   establish that Product was trained against this fixed half-MDV2 mixture.
2. PREPLAN fixes expert baseline, stop-only and mixture-loss mechanisms, 2 seeds,
   2 reused folds. No validation-selected blend/feature/width sweep is introduced.
3. Root implemented the neural objective; a delegated agent implemented nested
   teacher cache isolation. Initial missing-module tests failed, then passed with
   implementation. Root ran the combined suite: 24 tests passed. The reporting
   field correction received a separate six-test check.
4. Teacher reviewer verified identical architecture/legacy fit AST and identified
   an inconsistent per-target diagnostic label. Root corrected it before freezing.
   Reviewer also identified missing analysis/harness source binding; root added
   all v6 Python files to the student source manifest before freezing.
5. All 22 MDV2 teacher jobs completed, and four fold/seed packs passed assembly
   and load checks. They are training preparation, not 22 model hypotheses. One
   dynamic scheduler admitted workers according to CPU/memory; no process cap.
6. Prior structured history and old policy replay are retained. The replay did
   not justify adopting a new policy. This round is an agent-authored controlled
   objective experiment, not autonomous policy evolution or an RL experiment.

Results, curves and the next decision are written only after the frozen jobs
finish, in REPORT.md and R22_RESULTS.json. No official score enters ranking.
