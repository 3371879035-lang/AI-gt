# MassDream CPU continuation — GitHub archive

This folder is the **2026-09-27 continuation handoff** on top of `c9839d1b...`.

Read in this order:

1. `CHECKPOINT.json` — machine-readable state.
2. `CONTINUATION_REPORT.md` — what was actually run and what failed.
3. `VERIFICATION.json` / `CLEAN_VERIFICATION.json` — numeric and clean-extract checks.
4. `RESUME_LEDGER.md` — exact recovery decisions and completed work.
5. `CONTINUE_HERE.md` — how the next AI should resume without rerunning finished jobs.
6. `UPLOAD_MANIFEST.json` — identities of the full conversation delivery files and what is / is not stored in Git.

## Important boundary

The readable research state is committed here. The full 43,956,429-byte evidence archive and the exact 51,624-byte gzip source patch are identified by SHA256 in `UPLOAD_MANIFEST.json`, but **are not claimed to be stored in this Git tree**.

The continuation did not create a new official submission and did not verify a large performance breakthrough. It corrected replay coverage, completed 126 fold/control evaluations, and recorded 92 passing tests. See the report for limitations.

Do not overwrite frozen historical versions or mix confirmation outcomes back into `NEXT_DEVELOPMENT_HISTORY`.
